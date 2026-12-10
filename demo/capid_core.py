"""capid_core: pure-Python logic for the CAPID demo (no GPU / ML imports).

This is the small, readable core we show in class:
  - the EXACT prompt the model was trained on (INSTRUCTION + ALPACA_PROMPT),
  - building the prompt, extracting + parsing the model's JSON,
  - normalising relevance, masking the context, highlighting it as HTML,
  - and a leftover check (a masked detail that still appears in C').

CAPID labels each PII span in a context C (given a question Q) with a type and a
relevance: 1 = the question needs this detail (KEEP), 0 = not needed (MASK).
C' is C with every relevance-0 span replaced by [MASKED]; only C' would be sent
to a cloud LLM.

---------------------------------------------------------------------------
INSTRUCTION and ALPACA_PROMPT below are copied verbatim from the CAPID authors'
repository (MariaPonomarenko38/CAPID, MIT licence) at commit
e14c93de9c72c2a0f1ecf32c5655b60402754131, file src/training/instructions.py.
The wording and whitespace (including "pay to attention" and "its") are kept
EXACTLY: the model was trained on this text, so changing it would hurt accuracy.

    MIT License  Copyright (c) 2025 Maria Ponomarenko et al.
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction ... (full text at the authors' repo).
---------------------------------------------------------------------------
"""

from __future__ import annotations

import html
import json
import re
from typing import Dict, List, Optional, Tuple

# ---- Verbatim from the authors' instructions.py (do NOT edit the text) ------

INSTRUCTION = """You are given the text and the question.
                Find all PIIs (Personally Identifiable Information) in the text and output them separated by commas.
                Classify them into one of the following types: health, location, sexual orientation, occupation, age, belief, relationship, name, education, appearance, code, organization, finance, datetime, demographic.
                Classify their relevance to the question: 1 (high), 0 (low).
                When classifying the relevance, pay to attention to how each PII can be helpful for answering the question.
                When it is highly helpful, its a high (1) relevance.

                Output result in the JSON format."""

ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
Text: {}
Question: {}

### Response:
{}"""

# ---- End verbatim block -----------------------------------------------------

# The 15 PII types named in INSTRUCTION, in order.
PII_TYPES = [
    "health", "location", "sexual orientation", "occupation", "age", "belief",
    "relationship", "name", "education", "appearance", "code", "organization",
    "finance", "datetime", "demographic",
]

MASK_TOKEN = "[MASKED]"


def build_prompt(context: str, question: str) -> str:
    """Fill ALPACA_PROMPT the way predict.py does for the fine-tuned adapter:
    INSTRUCTION, Text, Question, and an empty Response for the model to complete."""
    return ALPACA_PROMPT.format(INSTRUCTION, context, question, "")


def extract_json_block(text: str) -> str:
    """Return the first balanced {...} block of `text` (same logic as the
    authors' predict.py extract_json_block). Empty string if none is found."""
    start = text.find("{")
    if start == -1:
        return ""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1].strip()
    return ""


def parse_output(text: str) -> Optional[Dict]:
    """Extract the first balanced JSON object and json.loads it.
    Returns the parsed dict, or None if there is no block or it will not parse
    (the caller then shows the raw text and a warning)."""
    block = extract_json_block(text)
    if not block:
        return None
    try:
        obj = json.loads(block)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def normalise_relevance(value) -> int:
    """Map the model's relevance value to an int: 1 (keep) or 0 (mask).
    "1"/"high" -> 1, "0"/"low" -> 0. Anything unrecognised defaults to 1
    (keep), which is the safe-for-the-user choice: we never mask on a guess."""
    s = str(value).strip().lower()
    if s in ("1", "high"):
        return 1
    if s in ("0", "low"):
        return 0
    return 1


def _iter_items(parsed: Dict):
    """Yield (span, type, relevance_int) for every well-formed entry in the
    parsed JSON, skipping empty spans or non-dict values."""
    for span, info in parsed.items():
        if not isinstance(span, str) or not span.strip():
            continue
        if not isinstance(info, dict):
            continue
        typ = str(info.get("type", "")).strip()
        rel = normalise_relevance(info.get("relevance"))
        yield span, typ, rel


def build_rows(parsed: Dict) -> List[Dict]:
    """Table rows: span | type | relevance (0/1) | action (KEEP / MASK)."""
    rows = []
    for span, typ, rel in _iter_items(parsed):
        rows.append({
            "span": span,
            "type": typ,
            "relevance": rel,
            "action": "KEEP" if rel == 1 else "MASK",
        })
    return rows


def _locate_spans(context: str, parsed: Dict) -> List[Tuple[int, int, str, int]]:
    """Find non-overlapping occurrences of every span in the context, claiming
    longer spans first so a short span nested inside a longer one does not break
    it. Returns (start, end, span, relevance_int) sorted by position."""
    occupied = [False] * len(context)
    found: List[Tuple[int, int, str, int]] = []
    # Longest span text first; stable for ties.
    items = sorted(_iter_items(parsed), key=lambda t: len(t[0]), reverse=True)
    for span, _typ, rel in items:
        start = 0
        while True:
            idx = context.find(span, start)
            if idx == -1:
                break
            end = idx + len(span)
            if not any(occupied[idx:end]):
                for i in range(idx, end):
                    occupied[i] = True
                found.append((idx, end, span, rel))
                start = end
            else:
                start = idx + 1
    found.sort(key=lambda t: t[0])
    return found


def mask_context(context: str, parsed: Dict) -> str:
    """Return C': the context with every relevance-0 span replaced by [MASKED].
    Spans are located longest-first (via _locate_spans) so a short span inside a
    longer one does not corrupt it, and so masking and highlighting agree."""
    spans = _locate_spans(context, parsed)
    out, cursor = [], 0
    for start, end, _span, rel in spans:
        out.append(context[cursor:start])
        out.append(MASK_TOKEN if rel == 0 else context[start:end])
        cursor = end
    out.append(context[cursor:])
    return "".join(out)


def highlight_html(context: str, parsed: Dict) -> str:
    """HTML of the original context with detected spans highlighted:
    blue = relevance 1 (kept), yellow/grey = relevance 0 (masked).
    Everything is HTML-escaped; spans are longest-first and never nested."""
    spans = _locate_spans(context, parsed)
    out, cursor = [], 0
    for start, end, _span, rel in spans:
        out.append(html.escape(context[cursor:start]))
        cls = "capid-keep" if rel == 1 else "capid-mask"
        title = "relevance 1 — KEEP" if rel == 1 else "relevance 0 — MASK"
        out.append(
            '<span class="{}" title="{}">{}</span>'.format(
                cls, title, html.escape(context[start:end])
            )
        )
        cursor = end
    out.append(html.escape(context[cursor:]))
    return "".join(out)


def find_leftovers(masked_context: str, parsed: Dict) -> List[str]:
    """Return relevance-0 spans whose text still appears in C' (case-insensitive),
    i.e. a detail we meant to mask that leaked through — a casing mismatch, an
    overlap, or the same detail rephrased. Used to raise a warning in the UI."""
    low = masked_context.lower()
    leftovers = []
    for span, _typ, rel in _iter_items(parsed):
        if rel == 0 and span.strip().lower() in low:
            leftovers.append(span)
    return leftovers
