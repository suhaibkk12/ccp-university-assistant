"""The agent: the model chooses an action, the program runs it and checks it.

The loop repeats until the request is finished. If an answer cannot be
verified, the agent hands the request to staff by opening a ticket itself.
"""
import json
import re

from . import tools
from .config import MAX_STEPS
from .prompts import RESULT, SYSTEM

ACTIONS = {"calculate_fee": tools.calculate_fee, "create_ticket": tools.create_ticket,
           "draft_email": tools.draft_email}


def parse_action(text):
    """Return (tool, args) from the model's reply, or None if it is not valid."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    tool, args = data.get("tool"), data.get("args")
    if tool not in (*ACTIONS, "search_handbook", "final_answer") or not isinstance(args, dict):
        return None
    return tool, args


def numbers(text):
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,.]*", text)}


def check_answer(args, evidence, titles, question):
    """Return a problem description, or None when the answer is supported."""
    answer, sources = args.get("answer"), args.get("sources", [])
    if not isinstance(answer, str) or not answer.strip():
        return "The answer is empty."
    if not isinstance(sources, list):
        return "sources must be a list."
    unknown = [s for s in sources if not isinstance(s, str) or s not in titles]
    if unknown:
        return f"These sources were not in the results: {unknown}."
    unsupported = numbers(answer) - numbers(evidence) - numbers(question)
    if unsupported:
        return f"These numbers are not in the results: {sorted(unsupported)}."
    return None


class Agent:
    def __init__(self, llm, retriever):
        self.llm, self.retriever = llm, retriever

    def run(self, question):
        """Handle one request. Returns the answer, its sources and every step."""
        question = question.strip()[:1000]
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question}]
        steps, evidence, titles, done = [], "", set(), set()
        bad_replies = failed_checks = 0

        while len(steps) < MAX_STEPS:
            reply = self.llm.reply(messages)
            action = parse_action(reply)
            valid = action is not None
            if not valid:
                bad_replies += 1
                if evidence and bad_replies > 1:
                    break
                action = ("search_handbook", {"query": question})
            tool, args = action
            if tool == "final_answer" and not evidence:
                # Never answer from memory: look in the handbook first.
                tool, args = "search_handbook", {"query": question}

            if tool == "final_answer":
                problem = check_answer(args, evidence, titles, question)
                if problem is None:
                    steps.append({"tool": tool, "args": args, "result": "Answer verified",
                                  "valid": valid})
                    return {"answer": args["answer"].strip(),
                            "sources": args.get("sources", []),
                            "steps": steps, "escalated": False}
                failed_checks += 1
                result = "Check failed. " + problem + " Correct the answer."
                if failed_checks > 1:
                    steps.append({"tool": tool, "args": args, "result": result,
                                  "valid": valid})
                    break
            else:
                key = json.dumps([tool, args], sort_keys=True)
                if key in done or (tool in ("create_ticket", "draft_email") and
                                   any(s["tool"] == tool and s["ok"] for s in steps)):
                    result, ok = "This action was already done. Use final_answer.", False
                else:
                    result, ok = self._run_tool(tool, args, titles)
                    done.add(key)
                if ok:
                    evidence += "\n" + result
            steps.append({"tool": tool, "args": args, "result": result, "valid": valid,
                          "ok": tool != "final_answer" and ok})
            messages += [{"role": "assistant", "content": json.dumps(
                             {"tool": tool, "args": args}, ensure_ascii=False)},
                         {"role": "user", "content": RESULT + result}]
        return self._escalate(question, steps)

    def _run_tool(self, tool, args, titles):
        try:
            if tool == "search_handbook":
                query = args.get("query")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("query must be text")
                found = self.retriever.search(query)
                titles.update(s.title for s in found)
                return "\n".join(s.as_text() for s in found) or "Nothing found.", True
            return ACTIONS[tool](**args), True
        except (TypeError, ValueError, OverflowError) as error:
            return f"Error: {error}", False

    def _escalate(self, question, steps):
        """Automatic fallback: no unverified answer reaches the student."""
        ticket = next((s["result"] for s in steps
                       if s["tool"] == "create_ticket" and s.get("ok")), None)
        if ticket is None:
            args = {"department": "Registrar Office", "subject": "Question from a student",
                    "details": question}
            ticket = tools.create_ticket(**args)
            steps.append({"tool": "create_ticket", "args": args, "result": ticket,
                          "valid": True, "ok": True, "automatic": True})
        return {"answer": "I could not confirm an answer from the handbook, so I passed "
                          f"your request to staff. {ticket}",
                "sources": [], "steps": steps, "escalated": True}
