# AI Chat Assistant (CCP project)

A general AI chatbot with RAG over documents and an AI agent that chooses its tools by itself.

**Live website:** https://ask-anything-ai-chat.netlify.app

The project has two versions:

| | Website version (`website/`) | Own-model version (`backend/`, `training/`) |
|---|---|---|
| Runs on | Netlify, public link | Your own computer |
| AI model | Claude Haiku 5.5, a ready-made model | Qwen2.5-1.5B, with a LoRA fine-tuning notebook |
| RAG | OpenAI embeddings, cosine similarity search | ChromaDB, hybrid search |
| Agent tools | documents, Wikipedia, calculator, tasks | documents, Wikipedia, calculator, tasks |

The website does not use the Qwen model, because Netlify cannot run it.

## CCP requirements

| Requirement | Where it is |
|---|---|
| 1. Pretrained LLM | Qwen2.5-1.5B-Instruct (own-model version) |
| 2. RAG with a custom dataset | `dataset/`, `backend/app/rag.py`, `website/lib/core.mjs` |
| 3. Fine-tuning | `training/finetune.ipynb` ([open in Colab](https://colab.research.google.com/github/suhaibkk12/ccp-university-assistant/blob/main/training/finetune.ipynb)) |
| 4. Deployment | `website/` on Netlify; own model with Ollama and FastAPI |
| 5. Agentic AI | `backend/app/agent.py`, `website/netlify/functions/chat.mjs` |

## How the agent works

1. It chooses a tool for the message, or answers directly.
2. The tool runs and the agent reads the result.
3. If one source has no answer, it tries another.
4. If a question has no answer in your files, it saves the question and answers it after you add the right document.

## Website version

The code is in `website/`. To deploy it from GitHub, set the Netlify base directory to `website`. Netlify AI Gateway supplies the AI keys, so there is no key in this repository.

# Own-model version: step by step

## Step 1: Install (one time)

You need a laptop with 8 GB RAM and about 5 GB free space.

1. Install Python 3.12 from python.org. On Windows, tick "Add Python to PATH".
2. Install Ollama from ollama.com.
3. Download or clone this repository, open a terminal in the project folder and run:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
```

On Mac or Linux the second line is `source .venv/bin/activate`.

## Step 2: Run it with the original model first

This proves that everything works before you spend time on training.

```
ollama pull paraphrase-multilingual
ollama pull qwen2.5:1.5b
ollama create base-assistant -f ollama/Modelfile.base
ollama create my-assistant -f ollama/Modelfile.base
python backend/run.py
```

Open http://localhost:8000. Tap an example question, then open "What the agent did".

## Step 3: Fine-tune the model

1. Open the notebook with the Colab link above.
2. Choose Runtime > Change runtime type > T4 GPU.
3. Run the cells in order. Upload `dataset/train.jsonl` and `dataset/val.jsonl` when it asks.
4. Download `loss.png`, `results.json` and `my-assistant.gguf`.
5. Put `my-assistant.gguf` in the `ollama` folder, then replace the model:

```
ollama create my-assistant -f ollama/Modelfile
```

## Step 4: Get the numbers for your report

```
python scripts/evaluate.py base-assistant my-assistant
```

It prints how often RAG finds the right passage, and compares the original model with your fine-tuned model. Use the numbers it prints, even if they are not perfect.

## Step 5: Deploy with a public link

1. Install `cloudflared` from Cloudflare's website.
2. Keep `python backend/run.py` running and open a second terminal:

```
cloudflared tunnel --url http://localhost:8000
```

3. It prints a link ending in `trycloudflare.com`. That link opens the full project on any phone.

The link works while your laptop and both terminals are on, and it changes each time you start it. The tunnel stops requests that take longer than about 100 seconds. For a permanent link, run the same project on a rented server.

## Change the dataset

- Quick: put PDF, TXT or MD files in `dataset/knowledge`. They are used for RAG without new training.
- For training as well: edit `dataset/source.py`, run `python dataset/make_dataset.py`, then repeat step 3. This rewrites the original files in `dataset/knowledge`.

## Tests

```
pip install pytest
cd backend
python -m pytest -q
```

## If something goes wrong

| Problem | Fix |
|---|---|
| "The AI model is not running" | Open Ollama |
| "Model ... is not installed" | Repeat step 2 |
| First answer is slow | Normal, the model is loading |
| Good passages are not found | Set `MIN_SCORE` lower, for example 0.25, in `backend/app/config.py` |
| Wrong passages are used | Set `MIN_SCORE` higher |

## Limits to mention in your report

- A 1.5B model is small, so it makes more mistakes than large commercial models, especially in Urdu.
- The training set is small and was written for this project.
- There are no accounts. Each browser gets a random secret ID that keeps its documents and tasks separate.
- Scanned PDFs without text are not supported.

## Viva questions

- **Why Qwen2.5-1.5B?** It has an open licence, supports many languages, and is small enough for a free GPU and a laptop.
- **Why both RAG and fine-tuning?** RAG gives facts that can be updated. Fine-tuning teaches behaviour: choosing actions and admitting when an answer is missing.
- **Why LoRA?** It trains only small extra matrices, so it needs much less memory.
- **How did you avoid cheating in the evaluation?** Validation topics are not in the training file.
- **What makes it agentic?** The model picks an action, a tool runs, the result is checked, and the agent tries another way if it failed.
- **Why hybrid search?** Vectors match meaning, and words match exact names and Roman Urdu technical terms.
- **How is the calculator safe?** It reads the expression as a syntax tree and allows only arithmetic. It never uses `eval`.
