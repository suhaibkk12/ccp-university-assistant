# AI Chat Assistant

[![Tests](https://github.com/suhaibkk12/ccp-university-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/suhaibkk12/ccp-university-assistant/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-live-00a862)](https://ask-anything-ai-chat.netlify.app)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhaibkk12/ccp-university-assistant/blob/main/training/finetune.ipynb)

A general-purpose AI chatbot that searches documents, uses tools and shows its sources. It works in any language, including English, Urdu and Roman Urdu.

**[Try the live demo](https://ask-anything-ai-chat.netlify.app)**

![Home screen of AI Chat Assistant](docs/images/home.jpg)

## Features

- **Retrieval-augmented generation (RAG):** answers from a built-in dataset and from PDF, TXT or MD files that users add.
- **AI agent:** chooses between document search, Wikipedia, a calculator and a task list, and can use several in one message.
- **Automatic follow-up:** saves questions it cannot answer from your files, then answers them when the right file is added.
- **Transparent answers:** shows the sources and each step the agent took.
- **Fine-tuning pipeline:** a LoRA notebook for Qwen2.5-1.5B, with before and after evaluation.

![The agent uses Wikipedia, the calculator and the task list in one answer](docs/images/agent.jpg)

## Architecture

```mermaid
flowchart LR
    U[User] --> C[Chat page]
    C --> A{AI agent}
    A --> D[Document search]
    A --> W[Wikipedia]
    A --> K[Calculator]
    A --> T[Task list]
    D --> V[(Vector index)]
    F[Built-in dataset and user files] --> V
    D --> A
    W --> A
    K --> A
    T --> A
    A --> R[Answer with sources]
```

The project has two deployments of the same design:

| | Website | Self-hosted |
|---|---|---|
| Code | [`website/`](website) | [`backend/`](backend), [`frontend/`](frontend) |
| Language model | Claude Haiku 5.5 | Qwen2.5-1.5B with LoRA fine-tuning |
| Embeddings | text-embedding-3-small | paraphrase-multilingual |
| Search | Cosine similarity | ChromaDB vectors and keyword matching |
| Storage | Netlify Blobs | ChromaDB and SQLite |
| Runs on | Netlify Functions | FastAPI and Ollama |

## Fine-tuning results

Qwen2.5-1.5B-Instruct was fine-tuned with LoRA on 263 examples for 3 epochs on a Google Colab GPU. The scores are from the validation set.

| Measure | Before | After |
|---|---|---|
| Chooses the right agent action | 26 / 32 | **30 / 32** |
| Admits that an answer is missing | 5 / 5 | 5 / 5 |
| Validation loss | 0.820 | **0.563** |

![Training and validation loss during fine-tuning](docs/images/fine-tuning.png)

Validation loss was lowest after the second epoch and rose slightly in the third, an early sign of overfitting. The validation set is small, so the scores are indicative. The live website uses a hosted model, not this one.

## Project structure

```
backend/     FastAPI server, RAG, agent and tests
frontend/    Chat page of the self-hosted version
website/     Netlify version: page, functions and tests
dataset/     Source data, RAG documents, training and validation sets
training/    LoRA fine-tuning notebook
ollama/      Model files for Ollama
scripts/     Evaluation script
docs/        Setup guide and images
```

## Getting started

**Self-hosted version:** you need Python 3.12 and [Ollama](https://ollama.com). In short:

```bash
pip install -r backend/requirements.txt
ollama pull paraphrase-multilingual
ollama pull qwen2.5:1.5b
ollama create my-assistant -f ollama/Modelfile.base
python backend/run.py
```

Then open http://localhost:8000. The [setup guide](docs/SETUP.md) covers fine-tuning, evaluation, a public link and troubleshooting.

**Website version:** create a Netlify project from this repository and set the base directory to `website`. Netlify AI Gateway supplies the AI credentials, so no API key is stored in the code.

## Tests

```bash
cd backend && pip install pytest && python -m pytest -q
cd website && npm ci && npm test
```

The backend tests use a stand-in for the language model, so they run without Ollama.

## Security

- API keys never reach the browser.
- Each browser gets a random secret ID, so users only see their own files and tasks.
- The calculator reads arithmetic only and never runs code.
- Requests are rate limited, and uploads are limited by type and size.
- Text in documents is treated as data, not as instructions.

## Limitations

- A 1.5B model is small, so it makes more mistakes than large commercial models, especially in Urdu.
- The training set is small and was written for this project.
- There are no accounts. Each browser gets a random secret ID that keeps its documents and tasks separate.
- Scanned PDFs without text are not supported.
