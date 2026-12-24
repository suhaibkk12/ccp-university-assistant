"""Loads the language model and generates replies."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ADAPTER_DIR, BASE_MODEL, MAX_NEW_TOKENS
from .prompts import chatml


class LocalLLM:
    def __init__(self, fine_tuned=True, base_model=BASE_MODEL, adapter_dir=ADAPTER_DIR):
        gpu = torch.cuda.is_available()
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=torch.float16 if gpu else torch.float32)
        if fine_tuned:
            if not (adapter_dir / "adapter_config.json").exists():
                raise FileNotFoundError("No fine-tuned model found. Run finetune.py first.")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model, str(adapter_dir)).merge_and_unload()
        self.model.to("cuda" if gpu else "cpu").eval()
        self.end_token = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

    @torch.inference_mode()
    def reply(self, messages, max_new_tokens=MAX_NEW_TOKENS):
        text = "".join(piece for piece, _ in chatml(messages, add_reply_start=True))
        inputs = self.tokenizer(text, return_tensors="pt",
                                add_special_tokens=False).to(self.model.device)
        output = self.model.generate(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
            top_p=None, top_k=None, eos_token_id=self.end_token,
            pad_token_id=self.end_token)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
