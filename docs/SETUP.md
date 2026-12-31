# Run the self-hosted version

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

1. Open the notebook in [Colab](https://colab.research.google.com/github/suhaibkk12/ccp-university-assistant/blob/main/training/finetune.ipynb).
2. Choose Runtime > Run all. The dataset loads from GitHub.
3. The Summary cell shows the scores before and after training, and the loss graph.
4. To use the model on your computer, set `EXPORT = True` in the last cell and run it. Put `my-assistant.gguf` in the `ollama` folder, then replace the model:

```
ollama create my-assistant -f ollama/Modelfile
```

## Step 4: Evaluate the model

```
python scripts/evaluate.py base-assistant my-assistant
```

It prints how often RAG finds the right passage, and compares the original model with your fine-tuned model.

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

## Troubleshooting

| Problem | Fix |
|---|---|
| "The AI model is not running" | Open Ollama |
| "Model ... is not installed" | Repeat step 2 |
| First answer is slow | Normal, the model is loading |
| Good passages are not found | Set `MIN_SCORE` lower, for example 0.25, in `backend/app/config.py` |
| Wrong passages are used | Set `MIN_SCORE` higher |
