"""Web app for the assistant. Run: python app.py --share"""
import argparse
import threading

import gradio as gr

from assistant import tools
from assistant.agent import Agent
from assistant.llm import LocalLLM
from assistant.rag import Retriever

EXAMPLES = ["Is the library open on Sunday?",
            "I have a 25% scholarship and 15 credit hours in BS Computer Science. What is my fee?",
            "The projector in Block B Room 4 is broken.",
            "Write an email to the Library asking to extend my loan.",
            "Where can I get a parking permit?"]
LABELS = {"search_handbook": "Searched the handbook", "calculate_fee": "Calculated the fee",
          "create_ticket": "Created a ticket", "draft_email": "Drafted an email",
          "final_answer": "Checked the answer"}


def build(agent):
    lock = threading.Lock()               # one request at a time on the GPU

    def ask(question):
        if not question or not question.strip():
            return "Please type a question.", []
        try:
            with lock:
                out = agent.run(question)
        except Exception as error:        # show a message instead of crashing
            print("Request failed:", repr(error))
            return "Something went wrong. Please try again.", []
        answer = out["answer"]
        if out["sources"]:
            answer += "\n\nSource: " + ", ".join(out["sources"])
        steps = [[i, LABELS[s["tool"]], s["result"]] for i, s in enumerate(out["steps"], 1)]
        return answer, steps

    def actions():
        return tools.recent("tickets")[1], tools.recent("email_drafts")[1]

    with gr.Blocks(title="Northfield University Assistant") as page:
        gr.Markdown("# Northfield University Assistant\nAsk about rules, fees and services, "
                    "report a problem, or ask for an email. Northfield is a fictional "
                    "university made for this project.")
        with gr.Tab("Ask"):
            question = gr.Textbox(label="Your request", lines=2, max_length=1000)
            button = gr.Button("Send", variant="primary")
            gr.Examples(EXAMPLES, question)
            answer = gr.Textbox(label="Answer", lines=5)
            steps = gr.Dataframe(headers=["Step", "What the agent did", "Result"],
                                 label="Agent steps", wrap=True,
                                 column_widths=["10%", "25%", "65%"])
        with gr.Tab("Agent actions") as tab:
            tickets = gr.Dataframe(headers=["ID", "Created", "Department", "Subject",
                                            "Details", "Status"], label="Tickets", wrap=True,
                                   column_widths=["7%", "18%", "18%", "20%", "27%", "10%"])
            emails = gr.Dataframe(headers=["ID", "Created", "To", "Subject", "Text"],
                                  label="Email drafts (never sent automatically)", wrap=True)
        gr.on([button.click, question.submit], ask, question, [answer, steps])
        tab.select(actions, None, [tickets, emails])
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="create a public link")
    parser.add_argument("--base", action="store_true", help="use the original model")
    options = parser.parse_args()
    build(Agent(LocalLLM(fine_tuned=not options.base), Retriever())).launch(
        share=options.share, server_name="0.0.0.0", server_port=7860)
