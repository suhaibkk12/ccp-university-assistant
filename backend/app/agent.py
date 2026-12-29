"""The AI agent: decide -> use a tool -> check the result -> try the next way by itself."""
import re
from . import prompts, tools


def numbers(text):
    text = re.sub(r"(?m)^\s*\d+[.)]\s", "", text)           # list numbering is not a fact
    return {n.rstrip(".") for n in re.findall(r"\d[\d.]*", re.sub(r"(?<=\d),(?=\d)", "", text))}


class Agent:
    def __init__(self, llm, library, store, wiki):
        self.llm, self.library, self.store, self.wiki = llm, library, store, wiki

    async def grounded(self, question, passages):
        """Answer only from passages. None = the answer is not there."""
        if not passages:
            return None
        text = await self.llm.chat(prompts.answer_messages(question, passages), temperature=0, max_tokens=400)
        if not text or "NOT_FOUND" in text:
            return None
        # Hallucination guard: a number that is in no passage was invented, so show the passage itself.
        allowed = numbers(question + " " + " ".join(f"{p['heading']} {p['text']}" for p in passages))
        return text if numbers(text) <= allowed else passages[0]["text"]

    async def run(self, message, user, history=()):
        steps, titles = [], self.library.titles(user)
        plan = await self.llm.chat_json(prompts.decide_messages(message, titles, history), prompts.DECIDE_SCHEMA)
        action, value = plan.get("action"), str(plan.get("input") or "").strip()
        if action not in prompts.ACTIONS:
            action = "chat"
        steps.append(f"Decided: {action.replace('_', ' ')}")

        def done(text, sources=()):
            return {"text": text, "sources": list(sources), "steps": steps}

        if action == "calculate":
            try:
                result = tools.calculate(value)
                steps.append(f"Calculated {value}")
                return done(f"{value} = **{result}**")
            except ValueError:
                steps.append("Not a plain calculation, answering directly")
        elif action == "save_task":
            self.store.add_task(user, value or message)
            steps.append("Saved the task")
            return done(f"Saved to your tasks: **{value or message}**")
        elif action == "list_tasks":
            rows = self.store.tasks(user)
            steps.append(f"Read {len(rows)} saved tasks")
            return done("\n".join(f"- {r['text']}" for r in rows) or "You have no saved tasks.")

        note = ""
        if action in ("search_documents", "wikipedia"):
            query = value or message
            order = ["documents", "wikipedia"] if action == "search_documents" else ["wikipedia", "documents"]
            for place in order:
                if place == "documents":
                    hits = await self.library.search(query, user)
                    if not hits and query != message:       # second try with the user's own words
                        hits = await self.library.search(message, user)
                    steps.append(f"Searched documents: {len(hits)} useful passages")
                    sources = [{"title": f"{h['title']} - {h['heading']}", "text": h["text"][:400]} for h in hits]
                else:
                    page = await self.wiki.search(query)
                    hits = [page] if page else []
                    steps.append(f"Searched Wikipedia: {page['title'] if page else 'nothing found'}")
                    sources = [{"title": f"Wikipedia: {page['title']}", "url": page["url"]}] if page else []
                answer = await self.grounded(message, hits)
                if answer:
                    steps.append("Checked the answer against the source")
                    return done(answer, sources)
                if hits:
                    steps.append("The answer was not in there, trying another way")
            self.store.wait(user, message, query)
            steps.append("Saved the question, to answer it when a new document is added")
            note = "\n\n*No source found. This answer is from the model's general knowledge, so please check it.*"
        text = await self.llm.chat(prompts.chat_messages(message, history))
        steps.append("Answered directly")
        return done((text or "Sorry, I could not write an answer. Please try again.") + note)

    async def answer_waiting(self):
        """Automation: after new documents arrive, answer old unanswered questions without being asked."""
        count = 0
        for row in self.store.waiting():
            hits = await self.library.search(row["query"], row["user"])
            answer = await self.grounded(row["question"], hits)
            if answer:
                self.store.resolve(row["id"], answer, f"{hits[0]['title']} - {hits[0]['heading']}")
                count += 1
        return count
