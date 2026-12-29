"""Prompts. The training dataset is generated with these SAME functions, so the
model is trained on exactly the text it sees when it is running."""
ACTIONS = ["chat", "search_documents", "wikipedia", "calculate", "save_task", "list_tasks"]

DECIDE_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ACTIONS}, "input": {"type": "string"}},
    "required": ["action", "input"],
}

DECIDE_SYSTEM = """You are the planner of an AI assistant. Choose ONE action for the user's message.
- search_documents: the question may be answered by the listed documents. input = a clear English search query.
- wikipedia: a factual question about a person, place, event or thing that is not in the documents. input = the topic name.
- calculate: arithmetic. input = only the expression, for example (45+55)*2
- save_task: the user wants to be reminded or to save something to do. input = the task text.
- list_tasks: the user asks to see saved tasks. input = empty.
- chat: greetings, writing, translation, coding, ideas and opinions. input = empty.
Reply with JSON only: {"action": "...", "input": "..."}"""

ANSWER_SYSTEM = """Answer the question using ONLY the passages. Reply in the language and script of the question (English, Urdu or Roman Urdu). Be short and clear.
If the passages do not contain the answer, reply with exactly: NOT_FOUND"""

CHAT_SYSTEM = """You are AI Chat Assistant, a friendly general-purpose assistant. Reply in the language and script the user writes in. Answer first, then only the detail that helps. Use Markdown when useful and fenced blocks for code. If you are not sure, say so."""


def decide_messages(message, titles, history=()):
    recent = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in list(history)[-4:]) or "none"
    docs = "; ".join(titles[:30]) or "none"
    return [{"role": "system", "content": DECIDE_SYSTEM},
            {"role": "user", "content": f"Documents: {docs}\nRecent chat: {recent}\nMessage: {message}"}]


def answer_messages(question, passages):
    text = "\n\n".join(f"[{i}] {p['title']} - {p['heading']}\n{p['text']}" for i, p in enumerate(passages, 1))
    return [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Passages:\n{text}\n\nQuestion: {question}"}]


def chat_messages(message, history=()):
    return [{"role": "system", "content": CHAT_SYSTEM}, *list(history)[-8:], {"role": "user", "content": message}]
