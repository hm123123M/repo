#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ScholarMate - 个人学习伴侣 Agent
功能：
- 自动抓取网页/文章，提取核心知识点并保存到知识库
- 生成 Anki 复习卡片
- 管理阅读进度，超期提醒
- 智能整理学习文件（按主题归类、搜索笔记）
- 基于记忆曲线的复习提醒
- 上下文压缩、历史搜索、流式对话
"""

import os
import json
import re
import argparse
import subprocess
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from openai import OpenAI
import requests
from bs4 import BeautifulSoup

# ================== 加载配置 ==================
load_dotenv()

BASE_URL = os.getenv("BASE_URL", "http://localhost:1234/v1")
API_KEY = os.getenv("API_KEY", "not-needed")
MODEL = os.getenv("MODEL", "local-model")

KNOWLEDGE_BASE_DIR = os.getenv("KNOWLEDGE_BASE_DIR", "./knowledge_base")
READING_PROGRESS_FILE = os.getenv("READING_PROGRESS_FILE", "./reading_progress.json")
REVIEW_SCHEDULE_FILE = os.getenv("REVIEW_SCHEDULE_FILE", "./review_schedule.json")
CONVERSATION_LOG = os.getenv("CONVERSATION_LOG", "./conversation.log")

# 确保目录存在
os.makedirs(KNOWLEDGE_BASE_DIR, exist_ok=True)

# 初始化 OpenAI 客户端（兼容 LMStudio / OpenRouter）
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# ================== 工具定义（function call） ==================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_and_summarize",
            "description": "抓取指定URL的网页内容，提取核心知识点并保存到知识库",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "要抓取的网页URL"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_anki_cards",
            "description": "根据关键词从知识库中检索笔记，生成Anki格式的复习卡片",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "搜索关键词"}
                },
                "required": ["keyword"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_reading",
            "description": "添加一本正在读的书或论文",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "author": {"type": "string"},
                    "due_date": {"type": "string", "description": "预计完成日期 YYYY-MM-DD"}
                },
                "required": ["title", "author", "due_date"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_progress",
            "description": "更新某篇阅读的进度百分比",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "percent": {"type": "number", "description": "0-100的数字"}
                },
                "required": ["title", "percent"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_reading_list",
            "description": "列出所有阅读项",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "scan_learning_folder",
            "description": "扫描指定目录下的学习文件（pdf, md, txt, docx）",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder_path": {"type": "string"}
                },
                "required": ["folder_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "move_by_topic",
            "description": "根据文件内容自动判断主题并移动到对应主题目录",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "target_topic": {"type": "string", "description": "可选，如果指定则直接移动到该主题"}
                },
                "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_notes",
            "description": "在知识库中全文搜索关键词",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string"}
                },
                "required": ["keyword"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_note",
            "description": "在知识库中新建一篇Markdown笔记",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["title", "content"]
            }
        }
    }
]

# ================== 工具实现 ==================

def fetch_and_summarize(url: str) -> str:
    """抓取网页，提取知识点并保存"""
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, 'html.parser')
        # 移除脚本和样式
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator='\n')
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        # 限制长度
        text = text[:8000]

        # 调用LLM提取知识点
        prompt = f"""请根据以下网页内容，提取5个最核心的知识点（每点一句话），并写一段100字以内的摘要。
输出格式：
摘要：...
知识点：
1. ...
2. ...
3. ...
4. ...
5. ...

网页内容：
{text}
"""
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        result = response.choices[0].message.content
        # 生成文件名
        from urllib.parse import urlparse
        domain = urlparse(url).netloc.replace('.', '_')
        date_str = datetime.now().strftime("%Y-%m-%d")
        filename = f"{date_str}_{domain}.md"
        filepath = os.path.join(KNOWLEDGE_BASE_DIR, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"# 来源: {url}\n")
            f.write(f"# 抓取时间: {datetime.now()}\n\n")
            f.write(result)
        extract_and_record_topics(result)
        return f"已保存知识点到 {filepath}\n\n{result}"
    except Exception as e:
        return f"抓取失败: {e}"

def generate_anki_cards(keyword: str) -> str:
    """生成Anki卡片"""
    notes = []
    for fname in os.listdir(KNOWLEDGE_BASE_DIR):
        if fname.endswith('.md'):
            with open(os.path.join(KNOWLEDGE_BASE_DIR, fname), 'r', encoding='utf-8') as f:
                content = f.read()
                if keyword.lower() in content.lower():
                    notes.append(content)
    if not notes:
        return f"没有找到包含 '{keyword}' 的笔记"
    combined = "\n\n---\n\n".join(notes)
    prompt = f"""请根据以下笔记内容，生成至少5对Anki问答卡片（Q&A格式）。每对卡片一行，问题和答案之间用制表符(\\t)分隔。
例如：
什么是梯度消失？\\t深度神经网络中，梯度在反向传播时逐渐变小到几乎为零，导致浅层权重不更新的现象。

笔记内容：
{combined[:6000]}
"""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5
    )
    cards = response.choices[0].message.content
    out_file = "anki_export.txt"
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(cards)
    return f"已生成Anki卡片，保存到 {out_file}\n\n{cards}"

def add_reading(title: str, author: str, due_date: str) -> str:
    """添加阅读项"""
    data = load_reading_progress()
    data.append({
        "title": title,
        "author": author,
        "due_date": due_date,
        "start_date": datetime.now().strftime("%Y-%m-%d"),
        "progress": 0
    })
    save_reading_progress(data)
    return f"已添加阅读: 《{title}》 作者:{author} 预计完成:{due_date}"

def update_progress(title: str, percent: float) -> str:
    """更新进度"""
    data = load_reading_progress()
    for item in data:
        if item["title"].lower() == title.lower():
            item["progress"] = min(100, max(0, percent))
            save_reading_progress(data)
            return f"已将《{title}》进度更新为 {percent}%"
    return f"未找到《{title}》"

def list_reading_list() -> str:
    """列出阅读列表"""
    data = load_reading_progress()
    if not data:
        return "暂无阅读项"
    lines = []
    for item in data:
        status = "✅" if item["progress"] >= 100 else "⏳"
        lines.append(f"{status} 《{item['title']}》 - {item['author']} - 进度:{item['progress']}% - 截止:{item['due_date']}")
    return "\n".join(lines)

def scan_learning_folder(folder_path: str) -> str:
    """扫描学习文件夹"""
    if not os.path.isdir(folder_path):
        return f"目录不存在: {folder_path}"
    exts = ('.pdf', '.md', '.txt', '.docx')
    files = []
    for root, dirs, filenames in os.walk(folder_path):
        for f in filenames:
            if f.lower().endswith(exts):
                full = os.path.join(root, f)
                stat = os.stat(full)
                files.append(f"{f} | 大小:{stat.st_size}B | 修改:{datetime.fromtimestamp(stat.st_mtime)}")
    if not files:
        return "未找到学习文件"
    return "\n".join(files[:50])  # 最多50个

def move_by_topic(file_path: str, target_topic: str = None) -> str:
    """按主题移动文件"""
    if not os.path.exists(file_path):
        return f"文件不存在: {file_path}"
    if target_topic:
        topic = target_topic
    else:
        # 读取文件内容（文本文件）
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                sample = f.read(2000)
        except:
            sample = ""
        prompt = f"请判断以下文件内容最可能属于哪个主题（如：机器学习、深度学习、NLP、Python、数学等）：\n{sample}"
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        topic = response.choices[0].message.content.strip()[:30]
    target_dir = os.path.join(KNOWLEDGE_BASE_DIR, "learning_library", topic)
    os.makedirs(target_dir, exist_ok=True)
    dest = os.path.join(target_dir, os.path.basename(file_path))
    import shutil
    shutil.move(file_path, dest)
    return f"已将文件移动到 {dest}"

def search_in_notes(keyword: str) -> str:
    """全文搜索笔记"""
    results = []
    for fname in os.listdir(KNOWLEDGE_BASE_DIR):
        if fname.endswith('.md'):
            path = os.path.join(KNOWLEDGE_BASE_DIR, fname)
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
                if keyword.lower() in content.lower():
                    # 提取匹配行
                    lines = content.splitlines()
                    matches = [line for line in lines if keyword.lower() in line.lower()]
                    snippet = "\n".join(matches[:3])
                    results.append(f"文件: {fname}\n片段: {snippet}\n")
    if not results:
        return f"未找到包含 '{keyword}' 的笔记"
    return "\n".join(results[:10])

def create_note(title: str, content: str) -> str:
    """创建笔记"""
    safe_title = re.sub(r'[\\/*?:"<>|]', '_', title)
    filename = f"{datetime.now().strftime('%Y-%m-%d')}_{safe_title}.md"
    filepath = os.path.join(KNOWLEDGE_BASE_DIR, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"# {title}\n\n{content}")
    return f"笔记已创建: {filepath}"

# 辅助函数：读写 JSON
def load_reading_progress():
    if os.path.exists(READING_PROGRESS_FILE):
        with open(READING_PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_reading_progress(data):
    with open(READING_PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_review_schedule():
    if os.path.exists(REVIEW_SCHEDULE_FILE):
        with open(REVIEW_SCHEDULE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_review_schedule(data):
    with open(REVIEW_SCHEDULE_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def record_review_topic(topic: str):
    """记录某个知识点被讨论过，用于复习提醒"""
    schedule = load_review_schedule()
    schedule[topic] = datetime.now().strftime("%Y-%m-%d")
    save_review_schedule(schedule)

def extract_and_record_topics(content: str):
    """从内容中提取关键词并记录到复习计划"""
    try:
        prompt = f"""请从以下内容中提取3-5个核心知识点关键词，每个关键词不超过5个字，用逗号分隔。
内容：
{content[:2000]}
"""
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        topics = response.choices[0].message.content.strip()
        for topic in topics.split("，"):
            topic = topic.strip()
            if topic and len(topic) <= 10:
                record_review_topic(topic)
    except Exception as e:
        print(f"提取知识点关键词失败: {e}")

def check_overdue_readings() -> Optional[str]:
    """检查超期阅读，返回提醒字符串"""
    data = load_reading_progress()
    today = datetime.now().date()
    overdue = []
    for item in data:
        if item["progress"] < 100:
            due = datetime.strptime(item["due_date"], "%Y-%m-%d").date()
            if due < today:
                days = (today - due).days
                overdue.append(f"《{item['title']}》超期{days}天")
    if overdue:
        return "阅读提醒：" + "；".join(overdue)
    return None

def check_review_needed() -> Optional[str]:
    """检查需要复习的知识点（超过7天未复习）"""
    schedule = load_review_schedule()
    today = datetime.now().date()
    need_review = []
    for topic, last_date_str in schedule.items():
        last_date = datetime.strptime(last_date_str, "%Y-%m-%d").date()
        if (today - last_date).days >= 7:
            need_review.append(topic)
    if need_review:
        return f"复习提醒：你已经超过7天没有复习以下知识点：{', '.join(need_review[:3])}。需要生成复习卡片吗？"
    return None

# ================== 上下文压缩 ==================
def compress_conversation(messages: List[Dict], max_rounds: int = 6, max_tokens: int = 4000) -> List[Dict]:
    """压缩对话历史"""
    # 估算token数（粗略：1字符≈0.5token）
    total_chars = sum(len(m["content"]) for m in messages if m["role"] != "system" and isinstance(m.get("content"), str))
    estimated_tokens = total_chars // 2
    if len(messages) <= max_rounds*2 + 1 and estimated_tokens < max_tokens:
        return messages
    print("\n[系统] 上下文过长，正在压缩历史记录...")
    system_msg = messages[0] if messages and messages[0]["role"] == "system" else None
    conv_msgs = messages[1:] if system_msg else messages
    split_idx = int(len(conv_msgs) * 0.7)
    to_compress = conv_msgs[:split_idx]
    keep_raw = conv_msgs[split_idx:]
    if not to_compress:
        return messages
    compress_prompt = "请用一段中文总结以下对话的核心内容（谁、做了什么、关键结论）：\n"
    for m in to_compress:
        if isinstance(m.get("content"), str):
            compress_prompt += f"{m['role']}: {m['content']}\n"
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": compress_prompt}],
            temperature=0.3
        )
        summary = response.choices[0].message.content
        new_messages = [{"role": "system", "content": f"【历史摘要】{summary}"}] + keep_raw
        if system_msg:
            new_messages.insert(0, system_msg)
        print("[系统] 压缩完成")
        return new_messages
    except Exception as e:
        print(f"[系统] 压缩失败: {e}")
        return messages

# ================== 历史搜索 ==================
def search_conversation_log(keyword: str) -> str:
    """在对话日志中搜索"""
    if not os.path.exists(CONVERSATION_LOG):
        return "暂无对话日志"
    try:
        with open(CONVERSATION_LOG, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        # 取最近200行
        recent = lines[-200:]
        matches = [line for line in recent if keyword.lower() in line.lower()]
        if not matches:
            return f"未找到包含 '{keyword}' 的对话记录"
        return "\n".join(matches[-20:])
    except Exception as e:
        return f"搜索失败: {e}"

# ================== 主动提醒注入 ==================
def get_active_reminders() -> str:
    """收集所有主动提醒"""
    reminders = []
    overdue = check_overdue_readings()
    if overdue:
        reminders.append(overdue)
    review = check_review_needed()
    if review:
        reminders.append(review)
    if reminders:
        return "\n[系统提醒]\n" + "\n".join(reminders)
    return ""

# ================== 主对话循环 ==================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="覆盖环境变量的模型名")
    args = parser.parse_args()
    global MODEL
    if args.model:
        MODEL = args.model

    print(f"ScholarMate 启动 | 模型: {MODEL}")
    print("命令: /exit 退出, /search <关键词> 搜索对话历史")
    print("-" * 50)

    # 系统提示词
    system_prompt = f"""你是ScholarMate，一个智能学习伴侣。今天是{datetime.now().strftime('%Y-%m-%d')}。
你有以下能力（通过function call实现）：
- fetch_and_summarize: 抓取网页并提取知识点保存
- generate_anki_cards: 生成Anki卡片
- add_reading / update_progress / list_reading_list: 阅读管理
- scan_learning_folder / move_by_topic / search_in_notes / create_note: 文件与笔记管理
请主动帮助用户管理学习过程。当用户提到网址时，主动调用fetch_and_summarize。当用户想要记忆卡片时，调用generate_anki_cards。
保持友好、鼓励的语气。"""

    messages = [{"role": "system", "content": system_prompt}]

    # 对话日志记录函数
    def log_conversation(user_msg, assistant_msg):
        with open(CONVERSATION_LOG, 'a', encoding='utf-8') as f:
            f.write(f"[{datetime.now()}] 用户: {user_msg}\n")
            f.write(f"[{datetime.now()}] 助手: {assistant_msg}\n")

    # 主动提醒（只提醒一次）
    reminders = get_active_reminders()
    if reminders:
        print(f"\n{reminders}\n")

    while True:
        user_input = input("\n你: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "/exit":
            print("再见，保持学习！")
            break
        if user_input.startswith("/search"):
            keyword = user_input[7:].strip()
            if not keyword:
                keyword = input("请输入搜索关键词: ")
            result = search_conversation_log(keyword)
            print(f"\n助手: {result}")
            continue

        # 添加用户消息
        messages.append({"role": "user", "content": user_input})

        # 上下文压缩
        messages = compress_conversation(messages)

        # 调用LLM（流式 + 工具）
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                stream=True,
                temperature=0.7
            )

            collected_content = []
            tool_calls = []
            print("\n助手: ", end="", flush=True)
            for chunk in response:
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="", flush=True)
                    collected_content.append(delta.content)
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        while len(tool_calls) <= idx:
                            tool_calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.id:
                            tool_calls[idx]["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                tool_calls[idx]["function"]["name"] = tc.function.name
                            if tc.function.arguments:
                                tool_calls[idx]["function"]["arguments"] += tc.function.arguments
            print()

            # 处理工具调用
            if tool_calls:
                # 过滤掉不完整的工具调用
                valid_tool_calls = [tc for tc in tool_calls if tc["function"]["name"] and tc["function"]["arguments"]]
                if valid_tool_calls:
                    messages.append({"role": "assistant", "content": None, "tool_calls": valid_tool_calls})
                    for tc in valid_tool_calls:
                        func_name = tc["function"]["name"]
                        args = json.loads(tc["function"]["arguments"])
                        print(f"[调用工具] {func_name}({args})")
                        # 映射函数
                        if func_name == "fetch_and_summarize":
                            result = fetch_and_summarize(**args)
                        elif func_name == "generate_anki_cards":
                            result = generate_anki_cards(**args)
                        elif func_name == "add_reading":
                            result = add_reading(**args)
                        elif func_name == "update_progress":
                            result = update_progress(**args)
                        elif func_name == "list_reading_list":
                            result = list_reading_list()
                        elif func_name == "scan_learning_folder":
                            result = scan_learning_folder(**args)
                        elif func_name == "move_by_topic":
                            result = move_by_topic(**args)
                        elif func_name == "search_in_notes":
                            result = search_in_notes(**args)
                        elif func_name == "create_note":
                            result = create_note(**args)
                        else:
                            result = "未知工具"
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": func_name,
                            "content": result
                        })
                    # 第二次调用生成最终回复
                    final_resp = client.chat.completions.create(
                        model=MODEL,
                        messages=messages,
                        temperature=0.7
                    )
                    final_answer = final_resp.choices[0].message.content
                    print(f"\n助手: {final_answer}")
                    messages.append({"role": "assistant", "content": final_answer})
                    log_conversation(user_input, final_answer)
            else:
                full_reply = "".join(collected_content)
                messages.append({"role": "assistant", "content": full_reply})
                log_conversation(user_input, full_reply)

            # 记录知识点（简单提取关键词用于复习提醒）
            # 从用户消息中提取可能的主题（可简化，此处略）
        except Exception as e:
            print(f"\n错误: {e}")
            messages.pop()  # 移除失败的用户消息

if __name__ == "__main__":
    main()