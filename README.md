# University Assistant: RAG, fine-tuning and agentic AI

An assistant for a fictional university (Northfield). It answers questions from the student handbook, calculates fees, reports problems to the right department and drafts emails.

| Project requirement | Where it is done |
| --- | --- |
| 1. Pretrained LLM | Qwen2.5-1.5B-Instruct (`assistant/config.py`, `assistant/llm.py`) |
| 2. RAG with a custom dataset | `data/handbook/` (37 sections), `assistant/rag.py` (FAISS and BM25) |
| 3. Fine-tuning | `build_dataset.py`, `finetune.py` (LoRA), `evaluate.py` |
| 4. Deployment | `app.py` (Gradio web app with a public link) |
| 5. Agentic AI | `assistant/agent.py`, `assistant/tools.py` |

## Run it (free Google Colab)
1. [Open the notebook in Colab](https://colab.research.google.com/github/suhaibkk12/ccp-university-assistant/blob/main/CCP_Project.ipynb).
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**. The last cell shows a public `gradio.live` link.

## Run it on a computer with an NVIDIA GPU
    pip install -r requirements.txt
    python build_dataset.py
    python finetune.py
    python app.py

Then open http://localhost:7860.

## Results
27 test requests, run on a Tesla T4 in Google Colab. Training took 3.3 minutes.

| System | Completed |
| --- | --- |
| Original model only | 0 / 27 |
| Original model + RAG agent | 3 / 27 |
| Fine-tuned model + RAG agent | 20 / 27 |

![Comparison of the three systems](results/comparison.png)

![Answer from the handbook with its source](results/app_rag.png)

## How the agent works
1. The model chooses one action: search the handbook, calculate a fee, create a ticket, draft an email or answer.
2. The program runs the action and gives the result back to the model.
3. Before an answer is shown, the program checks that its sources and numbers appear in the results.
4. If the check fails twice, the agent creates a ticket for staff instead of guessing.

Emails are only saved as drafts. The agent never sends them.
