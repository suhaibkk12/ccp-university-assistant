"""Creates the RAG documents (knowledge/*.md) and the fine-tuning files (train.jsonl, val.jsonl).
Run:  python dataset/make_dataset.py"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
from app.prompts import answer_messages, chat_messages, decide_messages  # noqa: E402
from source import OTHER, ROWS  # noqa: E402

random.seed(7)
TITLES = list(dict.fromkeys(r[0] for r in ROWS))
UPLOADS = [  # questions about documents that a user uploads
    ("Course outline", "What is the deadline in my course outline?", "course outline deadline"),
    ("Lab manual", "Lab manual mein experiment 3 kya hai?", "lab manual experiment 3"),
    ("Biology notes", "Explain mitosis from my notes", "mitosis"),
    ("Project report", "Summarise the conclusion of my report", "project report conclusion"),
    ("Physics chapter 2", "Meri file mein acceleration ke bare mein kya likha hai?", "acceleration"),
    ("Company policy", "How many leaves does the policy allow?", "leave policy number of leaves"),
    ("Recipe book", "What do I need for the biryani recipe in my file?", "biryani recipe ingredients"),
    ("English notes", "According to my document, what is a metaphor?", "metaphor definition"),
]


def passage(r):
    return {"title": r[0], "heading": r[1], "text": r[2]}


def row(messages, reply):
    return {"messages": [*messages, {"role": "assistant", "content": reply}]}


def act(action, value):
    return json.dumps({"action": action, "input": value})


def titles():
    return random.sample(TITLES, len(TITLES)) + ([random.choice(UPLOADS)[0]] if random.random() < .4 else [])


def build(rows, other, uploads, repeat):
    out = []
    for r in rows:
        questions = [(r[3], r[6]), (r[4], r[6]), (r[5], r[7])]
        for q, a in questions:
            out.append(row(decide_messages(q, titles()), act("search_documents", r[3].rstrip("?") if q == r[5] else q.rstrip("?"))))
            good = [r, *random.sample([x for x in rows if x is not r], 2)]
            random.shuffle(good)
            out.append(row(answer_messages(q, [passage(x) for x in good]), a))
        q = random.choice(questions)[0]                       # the answer is missing on purpose
        wrong = random.sample([x for x in rows if x[0] != r[0]], 2)
        out.append(row(answer_messages(q, [passage(x) for x in wrong]), "NOT_FOUND"))
        chat = [{"role": "user", "content": r[3]}, {"role": "assistant", "content": r[6]}]
        out.append(row(decide_messages(random.choice(["Explain more", "Is ke bare mein aur batao"]), titles(), chat),
                       act("search_documents", r[1])))
    for _ in range(repeat):
        out += [row(decide_messages(m, titles()), act(a, v)) for m, a, v in other]
        out += [row(decide_messages(m, [*random.sample(TITLES, 4), t]), act("search_documents", v)) for t, m, v in uploads]
    out.append(row(chat_messages("Hello"), "Hello! How can I help you today?"))
    random.shuffle(out)
    return out


def main():
    files = defaultdict(list)
    for r in ROWS:
        files[r[0]].append(f"## {r[1]}\n\n{r[2]}\n")
    folder = HERE / "knowledge"
    folder.mkdir(exist_ok=True)
    for title, parts in files.items():
        (folder / f"{title.replace(' ', '_')}.md").write_text("\n".join(parts), encoding="utf-8")
    # Validation topics are never seen in training, so the score shows learned behaviour, not memory.
    train = build([r for i, r in enumerate(ROWS) if i % 5 != 4], [o for i, o in enumerate(OTHER) if i % 5 != 4], UPLOADS[:6], 2)
    val = build([r for i, r in enumerate(ROWS) if i % 5 == 4], [o for i, o in enumerate(OTHER) if i % 5 == 4], UPLOADS[6:], 1)
    for name, data in (("train", train), ("val", val)):
        (HERE / f"{name}.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in data), encoding="utf-8")
        print(name, len(data), "examples")


if __name__ == "__main__":
    main()
