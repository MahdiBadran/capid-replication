"""fill_cache.py — run the real model once over the prepared examples and save
their outputs to demo/cached_outputs.json, so the page works in 'cached' mode
without a GPU.

Run on a GPU (after the model can load), with the authors' repo cloned so the
test.jsonl example can be resolved:

    CAPID_AUTHORS_DIR=/path/to/CAPID python demo/fill_cache.py

For the first test sample it also compares the parsed JSON with the authors'
saved 8B prediction (results/predicted_test_binary_llama8b.jsonl) and reports
whether they match.
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import capid_core as cc  # noqa: E402

EXAMPLES_PATH = os.path.join(HERE, "examples.json")
CACHE_PATH = os.path.join(HERE, "cached_outputs.json")


def _key(context: str, question: str) -> str:
    return context.strip() + "␟" + question.strip()


def resolve_test_jsonl(idx: int):
    authors_dir = os.environ.get("CAPID_AUTHORS_DIR", "")
    path = os.path.join(authors_dir, "data", "test.jsonl")
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    row = json.loads(lines[idx])
    return row["context"], row["question"], row.get("piis")


def authors_8b_prediction(idx: int):
    authors_dir = os.environ.get("CAPID_AUTHORS_DIR", "")
    path = os.path.join(authors_dir, "results", "predicted_test_binary_llama8b.jsonl")
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    return json.loads(lines[idx]).get("parsed")


def main():
    import model  # GPU import, only here

    with open(EXAMPLES_PATH, encoding="utf-8") as f:
        examples = json.load(f)["examples"]

    entries = {}
    for ex in examples:
        context, question, expected = ex.get("context", ""), ex.get("question", ""), ex.get("expected")
        if not context and "from_test_jsonl" in ex:
            context, question, expected = resolve_test_jsonl(ex["from_test_jsonl"])

        print("\n=== {} ===".format(ex["id"]))
        raw, seconds = model.predict(context, question)
        print("{:.2f}s  raw: {}".format(seconds, raw[:120]))

        entries[_key(context, question)] = {
            "example_id": ex["id"],
            "context": context,
            "question": question,
            "expected": expected,
            "raw_text": raw,
            "seconds": round(seconds, 3),
        }

        # Example 4: compare parsed JSON with the authors' saved 8B prediction.
        if "from_test_jsonl" in ex:
            parsed = cc.parse_output(raw)
            saved = authors_8b_prediction(ex["from_test_jsonl"])
            match = parsed == saved
            print("Example 4 vs authors' saved 8B prediction: {}".format(
                "MATCH ✓" if match else "DIFFERENT ✗"))
            if not match:
                print("  ours :", json.dumps(parsed, ensure_ascii=False))
                print("  saved:", json.dumps(saved, ensure_ascii=False))

    out = {
        "_comment": "Filled by demo/fill_cache.py. Keys are context + \\u241f + question.",
        "model_name": model.ADAPTER,
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "entries": entries,
    }
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n✅ Wrote {} entries to {}".format(len(entries), CACHE_PATH))


if __name__ == "__main__":
    main()
