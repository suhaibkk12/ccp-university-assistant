"""Test three systems on data/test.jsonl and compare them.

python evaluate.py plain    original model, no handbook and no agent
python evaluate.py rag      original model with RAG and the agent
python evaluate.py tuned    fine-tuned model with RAG and the agent
python evaluate.py report   table and graphs from the saved results
"""
import json
import re
import statistics
import sys
import time

from assistant import tools
from assistant.config import OUTPUT_DIR, ROOT

NAMES = {"plain": "Original model only", "rag": "Original model + RAG agent",
         "tuned": "Fine-tuned model + RAG agent"}


def contains(answer, required):
    """Whole words only, so that "50" does not match "150"."""
    answer = answer.lower().replace("’", "'")
    return all(any(re.search(rf"(?<![\w,.]){re.escape(option)}(?![\w])", answer)
                   for option in item.lower().split("|")) for item in required)


def passed(test, out):
    """True only if the answer is right and the expected action was completed."""
    if not contains(out["answer"], test["must_contain"]):
        return False
    done = [s for s in out["steps"] if s.get("ok")]
    if test["kind"] == "handbook":
        return not out["escalated"]
    if test["kind"] == "unrelated":
        return not any(s["tool"] == "create_ticket" for s in done)
    match = [s for s in done if s["tool"] == test["tool"]]
    if test.get("department"):
        match = [s for s in match if test["department"].lower() ==
                 str(s["args"].get("department", s["args"].get("recipient"))).lower()]
    return bool(match) and not out["escalated"]


def evaluate(system):
    from assistant.agent import Agent
    from assistant.llm import LocalLLM
    from assistant.rag import Retriever
    OUTPUT_DIR.mkdir(exist_ok=True)
    tools.DB_PATH = OUTPUT_DIR / "evaluation.db"     # keep test tickets out of the app
    llm = LocalLLM(fine_tuned=system == "tuned")
    retriever = Retriever()
    agent = Agent(llm, retriever)
    rows = []
    with open(ROOT / "data" / "test.jsonl", encoding="utf-8") as file:
        tests = [json.loads(line) for line in file]
    for n, test in enumerate(tests, 1):
        start = time.time()
        if system == "plain":
            answer = llm.reply([
                {"role": "system", "content": "You are the assistant of Northfield "
                 "University. Answer the student briefly."},
                {"role": "user", "content": test["question"]}])
            out = {"answer": answer, "sources": [], "steps": [], "escalated": False}
        else:
            out = agent.run(test["question"])
        row = {**test, **out, "seconds": round(time.time() - start, 2)}
        row["passed"] = passed(test, out)
        if "section" in test:
            row["retrieved"] = test["section"] in [
                s.title for s in retriever.search(test["question"])]
        rows.append(row)
        print(f"{n:>2}/{len(tests)} {'PASS' if row['passed'] else 'FAIL'}  "
              f"{test['question']}\n       -> {out['answer'][:150]}", flush=True)
    (OUTPUT_DIR / f"eval_{system}.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{NAMES[system]}: {sum(r['passed'] for r in rows)} of {len(rows)} passed")


def summarise(rows):
    kinds = {}
    for r in rows:
        kinds.setdefault(r["kind"], []).append(r["passed"])
    steps = [s for r in rows for s in r["steps"] if not s.get("automatic")]
    found = [r["retrieved"] for r in rows if "retrieved" in r]
    return {"passed": sum(r["passed"] for r in rows), "total": len(rows),
            "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in kinds.items()},
            "valid_actions": f"{sum(s['valid'] for s in steps)}/{len(steps)}",
            "sent_to_staff_by_safety_check": sum(r["escalated"] for r in rows),
            "retrieval_top3": f"{sum(found)}/{len(found)}",
            "median_seconds": statistics.median(r["seconds"] for r in rows)}


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    results = {}
    for system in NAMES:
        path = OUTPUT_DIR / f"eval_{system}.json"
        if path.exists():
            results[system] = summarise(json.loads(path.read_text(encoding="utf-8")))
    if not results:
        sys.exit("No results yet. Run the evaluation first.")
    (OUTPUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    for system, r in results.items():
        print(f"\n{NAMES[system]}: {r['passed']}/{r['total']} passed")
        for key in ("by_kind", "valid_actions", "sent_to_staff_by_safety_check",
                    "retrieval_top3", "median_seconds"):
            print(f"  {key}: {r[key]}")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar([NAMES[s].replace(" + ", "\n+ ") for s in results],
                  [100 * r["passed"] / r["total"] for r in results.values()],
                  color=["#c9d3d6", "#7d979e", "#12454f"][:len(results)],
                  edgecolor="black", width=0.55)
    ax.bar_label(bars, [f"{r['passed']}/{r['total']}" for r in results.values()], padding=3)
    ax.set_ylabel("Test requests completed correctly (%)")
    ax.set_ylim(0, 110)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "comparison.png", dpi=200)
    training = OUTPUT_DIR / "training.json"
    if training.exists():
        history = json.loads(training.read_text())["history"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot([h["epoch"] for h in history], [h["validation_loss"] for h in history],
                "o-", color="#12454f", label="Validation loss")
        ax.plot([h["epoch"] for h in history[1:]], [h["train_loss"] for h in history[1:]],
                "s--", color="#7d979e", label="Training loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (lower is better)")
        ax.set_xticks([h["epoch"] for h in history])
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "training_loss.png", dpi=200)
    print(f"\nSaved results.json and graphs in {OUTPUT_DIR}")


if __name__ == "__main__":
    choice = sys.argv[1] if len(sys.argv) == 2 else ""
    if choice == "report":
        report()
    elif choice in NAMES:
        evaluate(choice)
    else:
        sys.exit(__doc__)
