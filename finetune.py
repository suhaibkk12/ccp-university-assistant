"""Fine-tune the model with LoRA on data/train.jsonl.

LoRA freezes the original model and trains small extra matrices, so the job
fits on a free Colab GPU and the saved result is under 100 MB.
"""
import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from assistant.config import ADAPTER_DIR, BASE_MODEL, OUTPUT_DIR, ROOT
from assistant.prompts import chatml


def encode(example, tokenizer):
    """Token ids and labels. Only the assistant's replies are learned (-100 = ignore)."""
    ids, labels = [], []
    for text, is_reply in chatml(example["messages"]):
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids += tokens
        labels += tokens if is_reply else [-100] * len(tokens)
    return torch.tensor([ids]), torch.tensor([labels])


def load(name, tokenizer):
    with open(ROOT / "data" / f"{name}.jsonl", encoding="utf-8") as file:
        return [encode(json.loads(line), tokenizer) for line in file]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulate", type=int, default=4)
    args = parser.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    if not gpu:
        print("WARNING: no GPU found. In Colab choose Runtime > Change runtime type > GPU.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if gpu else torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])).to(device)
    weights = [p for p in model.parameters() if p.requires_grad]
    for p in weights:
        p.data = p.data.float()           # the trained part needs full precision
    trainable, total = sum(p.numel() for p in weights), sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} of {total:,} ({trainable / total:.2%})")

    train, validation = load("train", tokenizer), load("validation", tokenizer)
    print(f"Training examples: {len(train)}   Validation examples: {len(validation)}")
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.01)
    updates = math.ceil(len(train) / args.accumulate) * args.epochs
    warmup = max(1, updates // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: (
        (i + 1) / warmup if i < warmup
        else 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, updates - warmup)))))
    scaler = torch.amp.GradScaler(device, enabled=gpu)

    def loss_for(batch):
        ids, labels = (t.to(device) for t in batch)
        with torch.autocast(device, dtype=torch.float16, enabled=gpu):
            logits = model(input_ids=ids).logits
        return torch.nn.functional.cross_entropy(
            logits[0, :-1].float(), labels[0, 1:], ignore_index=-100)

    @torch.no_grad()
    def validate():
        model.eval()
        value = sum(loss_for(b).item() for b in validation) / len(validation)
        model.train()
        return value

    history = [{"epoch": 0, "train_loss": None, "validation_loss": validate()}]
    print(f"Before training: validation loss {history[0]['validation_loss']:.4f}")
    start, best = time.time(), float("inf")
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train)
        running = 0.0
        for i, batch in enumerate(train, 1):
            loss = loss_for(batch)
            running += loss.item()
            scaler.scale(loss / args.accumulate).backward()
            if i % args.accumulate == 0 or i == len(train):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(weights, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                schedule.step()
            if i % 50 == 0:
                print(f"  epoch {epoch}  {i}/{len(train)}  loss {running / i:.4f}", flush=True)
        value = validate()
        history.append({"epoch": epoch, "train_loss": running / len(train),
                        "validation_loss": value})
        print(f"Epoch {epoch}: train loss {running / len(train):.4f}, "
              f"validation loss {value:.4f}", flush=True)
        if value < best:                  # keep the best version, not the last one
            best = value
            model.save_pretrained(ADAPTER_DIR)

    info = {"base_model": args.model, "trainable_parameters": trainable,
            "total_parameters": total, "train_examples": len(train),
            "validation_examples": len(validation), "epochs": args.epochs,
            "learning_rate": args.lr, "minutes": round((time.time() - start) / 60, 1),
            "device": torch.cuda.get_device_name(0) if gpu else "CPU", "history": history}
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "training.json").write_text(json.dumps(info, indent=2))
    print(f"Saved the fine-tuned adapter to {ADAPTER_DIR} ({info['minutes']} minutes)")


if __name__ == "__main__":
    main()
