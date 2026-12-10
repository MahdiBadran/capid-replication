"""CAPID live demo — a chat-style Gradio page.

Type a CONTEXT and a QUESTION; the page shows the detected PII spans highlighted
(blue = kept, yellow = masked), a label table, the masked text C' that would be
sent to a cloud LLM, the raw model JSON, and warnings. Previous queries stay
above, like a chat.

Three modes (env CAPID_MODE or the dropdown):
  live   — the real model on a GPU (demo/model.py).
  cached — prepared examples answered from demo/cached_outputs.json; any other
           input shows "live model not loaded".
  mock   — fake but well-formed JSON, for building the UI on a laptop (no GPU).

Run locally (laptop, no GPU):  CAPID_MODE=mock python demo/app.py
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import gradio as gr

import capid_core as cc

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_PATH = os.path.join(HERE, "examples.json")
CACHE_PATH = os.path.join(HERE, "cached_outputs.json")

MODES = ["mock", "cached", "live"]
DEFAULT_MODE = os.environ.get("CAPID_MODE", "mock").strip().lower()
if DEFAULT_MODE not in MODES:
    DEFAULT_MODE = "mock"


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def _key(context: str, question: str) -> str:
    return context.strip() + "␟" + question.strip()


def load_examples() -> List[Dict]:
    with open(EXAMPLES_PATH, encoding="utf-8") as f:
        data = json.load(f)
    examples = data.get("examples", [])
    # Resolve the example sourced from the authors' test.jsonl (not retyped):
    # prefer the cache (filled from the file on the GPU run), then the file via
    # CAPID_AUTHORS_DIR if present.
    cache = load_cache()
    for ex in examples:
        if ex.get("context") or "from_test_jsonl" not in ex:
            continue
        idx = ex["from_test_jsonl"]
        filled = _resolve_from_test_jsonl(idx)
        if filled is None:
            # Fall back to any cache entry that recorded this example's text.
            for entry in cache.get("entries", {}).values():
                if entry.get("example_id") == ex["id"]:
                    filled = (entry.get("context", ""), entry.get("question", ""),
                              entry.get("expected"))
                    break
        if filled is not None:
            ex["context"], ex["question"], ex["expected"] = filled
    return examples


def _resolve_from_test_jsonl(idx: int) -> Optional[Tuple[str, str, Optional[Dict]]]:
    authors_dir = os.environ.get("CAPID_AUTHORS_DIR", "")
    if not authors_dir:
        return None
    path = os.path.join(authors_dir, "data", "test.jsonl")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    if idx >= len(lines):
        return None
    row = json.loads(lines[idx])
    return row.get("context", ""), row.get("question", ""), row.get("piis")


def load_cache() -> Dict:
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"entries": {}}


# --------------------------------------------------------------------------- #
# The three generation backends -> (raw_text, seconds, note)
# --------------------------------------------------------------------------- #

_MODEL = None  # lazy: do not import GPU code until live mode is used.


def generate(context: str, question: str, mode: str) -> Tuple[Optional[str], float, str]:
    if mode == "live":
        return _generate_live(context, question)
    if mode == "cached":
        return _generate_cached(context, question)
    return _generate_mock(context, question)


def _generate_live(context: str, question: str) -> Tuple[Optional[str], float, str]:
    global _MODEL
    if _MODEL is None:
        import model as model_module  # imports unsloth/torch — GPU only
        _MODEL = model_module
    raw, seconds = _MODEL.predict(context, question)
    return raw, seconds, "live model"


def _generate_cached(context: str, question: str) -> Tuple[Optional[str], float, str]:
    cache = load_cache()
    entry = cache.get("entries", {}).get(_key(context, question))
    if entry is None:
        return None, 0.0, "live model not loaded"
    return entry.get("raw_text", ""), float(entry.get("seconds", 0.0)), "cached"


def _generate_mock(context: str, question: str) -> Tuple[Optional[str], float, str]:
    """Fake but well-formed JSON for UI development. If the input matches a
    prepared example we reuse its expected labels so the page looks realistic;
    otherwise we tag a few spans with a naive heuristic."""
    t0 = time.time()
    for ex in load_examples():
        if ex.get("expected") and _key(ex.get("context", ""), ex.get("question", "")) == _key(context, question):
            return json.dumps(ex["expected"], ensure_ascii=False), time.time() - t0, "mock (example labels)"
    obj: Dict[str, Dict[str, str]] = {}
    for m in re.finditer(r"\b\d{1,3}[- ]?year[- ]?old\b|\$[\d,]+|\b\d{2,}\b", context):
        obj[m.group(0)] = {"type": "age" if "year" in m.group(0) else "finance", "relevance": "0"}
    for m in re.finditer(r"\b[A-Z][a-z]+\b", context):
        obj.setdefault(m.group(0), {"type": "name", "relevance": "0"})
        if len(obj) >= 6:
            break
    if not obj:
        obj = {"(no PII found)": {"type": "name", "relevance": "1"}}
    return json.dumps(obj, ensure_ascii=False), time.time() - t0, "mock"


# --------------------------------------------------------------------------- #
# Rendering one chat card
# --------------------------------------------------------------------------- #

def _rel_badge(rel_int: int) -> str:
    if rel_int == 1:
        return '<span class="badge keep">1 · KEEP</span>'
    return '<span class="badge mask">0 · MASK</span>'


def _table_html(parsed: Dict) -> str:
    rows = cc.build_rows(parsed)
    if not rows:
        return "<p><em>No spans in the parsed JSON.</em></p>"
    body = []
    for r in rows:
        body.append(
            "<tr><td dir='auto'>{span}</td><td>{type}</td><td>{rel}</td></tr>".format(
                span=html.escape(r["span"]),
                type=html.escape(r["type"]),
                rel=_rel_badge(r["relevance"]),
            )
        )
    return (
        "<table class='capid-table'><thead><tr>"
        "<th>span</th><th>type</th><th>relevance · action</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def _expected_html(parsed: Dict, expected: Optional[Dict]) -> str:
    if not expected:
        return ""
    model_by_span = {s.strip().lower(): (t, r) for s, t, r in cc._iter_items(parsed)}
    rows = []
    for span, info in expected.items():
        exp_type = str(info.get("type", "")).strip()
        exp_rel = cc.normalise_relevance(info.get("relevance"))
        got = model_by_span.get(span.strip().lower())
        if got is None:
            model_cell, ok = "<em>missed</em>", False
        else:
            got_type, got_rel = got
            model_cell = "{} · {}".format(html.escape(got_type), _rel_badge(got_rel))
            ok = (got_rel == exp_rel)
        mark = "✓" if ok else "✗"
        rows.append(
            "<tr class='{cls}'><td dir='auto'>{span}</td><td>{et} · {er}</td>"
            "<td>{mc}</td><td class='mark'>{mk}</td></tr>".format(
                cls="ok" if ok else "bad",
                span=html.escape(span), et=html.escape(exp_type),
                er=_rel_badge(exp_rel), mc=model_cell, mk=mark,
            )
        )
    return (
        "<details class='expected'><summary>Expected vs model (relevance)</summary>"
        "<table class='capid-table'><thead><tr>"
        "<th>span</th><th>expected</th><th>model</th><th>rel ✓</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></details>"
    )


def render_card(context: str, question: str, raw: Optional[str], seconds: float,
                note: str, expected: Optional[Dict]) -> str:
    q = "<div class='q'><b>Q:</b> <span dir='auto'>{}</span></div>".format(html.escape(question))
    meta = "<div class='meta'>source: {} · {:.2f}s</div>".format(html.escape(note), seconds)

    if raw is None:
        warn = ("<div class='warn'>⚠️ live model not loaded — this input is not in the "
                "cached examples. Switch to a prepared example, or run in live mode on a GPU.</div>")
        return "<div class='card'>{}{}{}</div>".format(q, meta, warn)

    parsed = cc.parse_output(raw)
    warnings = []
    if parsed is None:
        warnings.append("⚠️ The model output could not be parsed as JSON — showing the raw text below.")
        parsed_for_views = {}
    else:
        parsed_for_views = parsed

    highlighted = cc.highlight_html(context, parsed_for_views)
    masked = cc.mask_context(context, parsed_for_views)
    leftovers = cc.find_leftovers(masked, parsed_for_views)
    if leftovers:
        warnings.append("⚠️ Masked detail still present in C': " +
                        html.escape(", ".join(leftovers)))

    parts = [q, meta]
    for w in warnings:
        parts.append("<div class='warn'>{}</div>".format(w))

    parts.append("<div class='label'>Context — detected PII</div>")
    parts.append("<div class='ctx' dir='auto'>{}</div>".format(highlighted))

    if parsed is not None:
        parts.append(_table_html(parsed))
        parts.append(_expected_html(parsed, expected))

    parts.append("<div class='label'>C' — what would be sent to the cloud LLM</div>")
    parts.append("<div class='masked' dir='auto'>{}</div>".format(html.escape(masked)))

    pretty = raw
    if parsed is not None:
        pretty = json.dumps(parsed, ensure_ascii=False, indent=2)
    parts.append(
        "<details class='raw'><summary>Raw model JSON</summary>"
        "<pre dir='auto'>{}</pre></details>".format(html.escape(pretty))
    )
    return "<div class='card'>{}</div>".format("".join(parts))


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #

LEGEND = (
    "<div class='legend'>"
    "<span class='chip keep'>relevance 1 — KEEP (sent)</span>"
    "<span class='chip mask'>relevance 0 — MASK (hidden)</span>"
    "</div>"
)

CSS = """
#capid-root { font-size: 18px; }
.mode-banner { font-size: 20px; font-weight: 700; padding: 10px 14px; border-radius: 8px;
  background: #1f2937; color: #fff; margin-bottom: 8px; }
.mode-banner .live { color:#4ade80; } .mode-banner .cached { color:#fbbf24; }
.mode-banner .mock { color:#f87171; }
.legend { margin: 6px 0 12px; }
.chip { display:inline-block; padding:4px 10px; border-radius:6px; margin-right:10px; font-weight:600; }
.chip.keep, .badge.keep, .card .capid-keep { background:#bfdbfe; color:#1e3a8a; }
.chip.mask, .badge.mask, .card .capid-mask { background:#fde68a; color:#78350f; }
/* Fixed light surface + dark text so the card stays readable in any theme. */
.card { border:1px solid #d1d5db; border-radius:10px; padding:14px 16px; margin:12px 0;
  background:#ffffff; color:#111827; }
.card .q { font-size:19px; margin-bottom:4px; color:#111827 !important; }
.card .meta { color:#6b7280 !important; font-size:14px; margin-bottom:8px; }
.card .label { font-weight:700; margin:12px 0 4px; color:#111827 !important; }
.card .ctx, .card .masked { font-size:19px; line-height:1.7; padding:10px 12px;
  border-radius:8px; background:#f9fafb; border:1px solid #e5e7eb; color:#111827 !important; }
.card .ctx .capid-keep, .card .ctx .capid-mask { padding:2px 4px; border-radius:4px; font-weight:600; }
.card .capid-keep { color:#1e3a8a !important; } .card .capid-mask { color:#78350f !important; }
.badge { padding:2px 8px; border-radius:6px; font-weight:700; white-space:nowrap; }
.capid-table { border-collapse:collapse; width:100%; margin:8px 0; font-size:17px; }
.capid-table th, .capid-table td { border:1px solid #e5e7eb; padding:6px 10px; text-align:left; color:#111827 !important; }
.capid-table th { background:#f3f4f6; color:#111827 !important; }
.card details summary { color:#111827 !important; }
.capid-table tr.ok td { background:#f0fdf4; } .capid-table tr.bad td { background:#fef2f2; }
.capid-table td.mark { font-weight:800; text-align:center; }
.warn { background:#fef3c7; border:1px solid #f59e0b; color:#78350f; padding:8px 12px;
  border-radius:8px; margin:8px 0; font-weight:600; }
.raw pre { background:#111827; color:#e5e7eb; padding:12px; border-radius:8px; overflow:auto; font-size:15px; }
details.expected summary, details.raw summary { cursor:pointer; font-weight:700; margin:8px 0; }
"""


def mode_banner(mode: str) -> str:
    desc = {
        "live": "real model on GPU",
        "cached": "prepared examples from cache (no GPU)",
        "mock": "fake JSON for UI development (no GPU)",
    }[mode]
    return ("<div class='mode-banner'>Mode: <span class='{m}'>{M}</span> — {d}</div>"
            .format(m=mode, M=mode.upper(), d=desc))


def build_ui() -> gr.Blocks:
    examples = load_examples()
    ex_lookup = {ex["id"]: ex for ex in examples}

    with gr.Blocks(css=CSS, title="CAPID live demo", theme=gr.themes.Soft()) as demo:
        gr.HTML("<div id='capid-root'></div>")
        gr.Markdown("# CAPID — Context-Aware PII Detection (live demo)")
        banner = gr.HTML(mode_banner(DEFAULT_MODE))
        gr.HTML(LEGEND)

        with gr.Row():
            mode = gr.Dropdown(MODES, value=DEFAULT_MODE, label="Mode", scale=1)

        history = gr.State([])
        history_html = gr.HTML("")

        with gr.Row():
            context = gr.Textbox(label="Context (text about yourself)", lines=4,
                                 placeholder="e.g. I'm a 34-year-old nurse in Ramallah...")
        with gr.Row():
            question = gr.Textbox(label="Question", lines=2,
                                  placeholder="e.g. What should I eat during long night shifts?")
        with gr.Row():
            submit = gr.Button("Detect PII →", variant="primary", scale=2)
            clear = gr.Button("Clear chat", scale=1)

        gr.Markdown("**Examples:**")
        with gr.Row():
            ex_buttons = [gr.Button(ex["label"]) for ex in examples]

        # --- callbacks ---
        def on_mode(m):
            return mode_banner(m)

        def on_submit(ctx, qst, m, hist):
            ctx = (ctx or "").strip()
            qst = (qst or "").strip()
            if not ctx or not qst:
                return hist, _join(hist)
            raw, seconds, note = generate(ctx, qst, m)
            expected = None
            for ex in load_examples():
                if _key(ex.get("context", ""), ex.get("question", "")) == _key(ctx, qst):
                    expected = ex.get("expected")
                    break
            card = render_card(ctx, qst, raw, seconds, note, expected)
            hist = hist + [card]
            return hist, _join(hist)

        def _join(hist):
            # newest first
            return "".join(reversed(hist))

        def on_clear():
            return [], ""

        mode.change(on_mode, inputs=mode, outputs=banner)
        submit.click(on_submit, inputs=[context, question, mode, history],
                     outputs=[history, history_html])
        clear.click(on_clear, outputs=[history, history_html])

        def fill(ex_id):
            ex = ex_lookup[ex_id]
            return ex.get("context", ""), ex.get("question", "")

        for btn, ex in zip(ex_buttons, examples):
            btn.click(lambda eid=ex["id"]: fill(eid), outputs=[context, question])

    return demo


if __name__ == "__main__":
    share = os.environ.get("CAPID_SHARE", "0") == "1"
    build_ui().launch(share=share)
