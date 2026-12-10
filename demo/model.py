"""model.py — load the CAPID model once and expose predict(context, question).

This matches how the paper's results were produced in this repo:
  - base unsloth/Meta-Llama-3.1-8B-bnb-4bit + LoRA adapter ponoma16/capid-llama8b-lora,
    loaded with unsloth FastLanguageModel, load_in_4bit=True, max_seq_length=2048;
  - ONE sample at a time (batch size 1, NO padding) — batching with left padding
    broke the model in our runs (span F1 0.97 -> 0.54);
  - greedy decoding (do_sample=False), max_new_tokens=512, plus a stopping
    criterion that halts as soon as the first JSON object closes (balanced braces),
    the same cut point the authors' parser uses.

GPU only (needs CUDA). Nothing here is imported by capid_core or by app.py until
live mode is actually used. HF repos are public/ungated; a token is read from the
environment (HF_TOKEN) only if present.
"""

from __future__ import annotations

import os
import time
from typing import Tuple

import torch
from transformers import StoppingCriteria, StoppingCriteriaList
from unsloth import FastLanguageModel

import capid_core as cc

BASE_MODEL = os.environ.get("CAPID_BASE_MODEL", "unsloth/Meta-Llama-3.1-8B-bnb-4bit")
ADAPTER = os.environ.get("CAPID_ADAPTER", "ponoma16/capid-llama8b-lora")
MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 512

_model = None
_tokenizer = None


class FirstJSONDone(StoppingCriteria):
    """Stop generation once the first balanced {...} object has closed — the
    same place the authors' parser cuts the output (see predict_bs1_json.diff)."""

    def __init__(self, tokenizer, n_prompt_tokens: int):
        self.tok = tokenizer
        self.n = n_prompt_tokens

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        text = self.tok.decode(input_ids[0, self.n:], skip_special_tokens=True)
        start = text.find("{")
        if start == -1:
            return False
        depth = 0
        for ch in text[start:]:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return True
        return False


def load():
    """Load base + adapter once (idempotent). Returns (model, tokenizer)."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    token = os.environ.get("HF_TOKEN") or None  # repos are public; token optional
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=ADAPTER,          # unsloth resolves the base from the adapter config
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
        token=token,
    )
    FastLanguageModel.for_inference(model)
    _model, _tokenizer = model, tokenizer
    return _model, _tokenizer


def predict(context: str, question: str) -> Tuple[str, float]:
    """Run the model on ONE (context, question) and return (raw_text, seconds).
    raw_text is the decoded generation AFTER the prompt (what the parser reads)."""
    model, tokenizer = load()
    prompt = cc.build_prompt(context, question)

    # batch size 1, no padding (deliberately — see module docstring).
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=MAX_SEQ_LENGTH).to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    stopper = StoppingCriteriaList([FirstJSONDone(tokenizer, n_prompt)])

    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            stopping_criteria=stopper,
        )
    seconds = time.time() - t0

    # Decode only the generated continuation (drop the prompt tokens).
    gen_ids = out[0, n_prompt:]
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return raw_text, seconds


if __name__ == "__main__":
    # tiny manual smoke test on a GPU
    r, s = predict("I'm a 34-year-old nurse in Ramallah.",
                   "What should I eat during long night shifts?")
    print("{:.2f}s\n{}".format(s, r))
