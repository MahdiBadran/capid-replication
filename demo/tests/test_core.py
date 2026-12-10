"""CPU-only unit tests for capid_core. Run: pytest demo/tests/ -q"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import capid_core as cc  # noqa: E402


# ---- prompt fidelity --------------------------------------------------------

def test_instruction_keeps_training_typos():
    # The model was trained on this exact text; the typos must stay.
    assert "pay to attention" in cc.INSTRUCTION
    assert "its a high (1) relevance" in cc.INSTRUCTION


def test_build_prompt_structure():
    p = cc.build_prompt("Alice is 30.", "How old?")
    assert "### Instruction:" in p
    assert "Text: Alice is 30." in p
    assert "Question: How old?" in p
    # Response is left empty for the model to complete.
    assert p.rstrip().endswith("### Response:")


# ---- JSON extraction / parsing ---------------------------------------------

def test_extract_first_balanced_block():
    raw = 'noise {"a": {"type": "name", "relevance": "1"}} trailing {ignored}'
    block = cc.extract_json_block(raw)
    assert block == '{"a": {"type": "name", "relevance": "1"}}'


def test_extract_handles_nested_braces():
    raw = '{"x": {"type": "age", "relevance": "0"}}'
    assert cc.extract_json_block(raw) == raw


def test_parse_output_ok():
    parsed = cc.parse_output('{"Alice": {"type": "name", "relevance": "1"}}')
    assert parsed == {"Alice": {"type": "name", "relevance": "1"}}


def test_parse_output_malformed_returns_none():
    assert cc.parse_output('{"Alice": {"type": "name"') is None
    assert cc.parse_output("no json here") is None


# ---- relevance normalisation ------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    ("1", 1), ("0", 0), ("high", 1), ("low", 0),
    ("High", 1), (" LOW ", 0), (1, 1), (0, 0),
])
def test_normalise_relevance(value, expected):
    assert cc.normalise_relevance(value) == expected


def test_normalise_relevance_unknown_defaults_keep():
    # Unknown -> keep (1): we never mask on a guess.
    assert cc.normalise_relevance("maybe") == 1


# ---- masking ----------------------------------------------------------------

def test_mask_only_relevance_zero():
    ctx = "I am a nurse and I live in Ramallah."
    parsed = {
        "nurse": {"type": "occupation", "relevance": "1"},
        "Ramallah": {"type": "location", "relevance": "0"},
    }
    masked = cc.mask_context(ctx, parsed)
    assert "nurse" in masked
    assert "Ramallah" not in masked
    assert "[MASKED]" in masked


def test_mask_longest_first_nested_span():
    # A short relevance-0 span nested in a longer relevance-1 span must not
    # corrupt the kept span: the longer span claims the region first.
    ctx = "He studied at the University of Toronto last year."
    parsed = {
        "University of Toronto": {"type": "education", "relevance": "1"},
        "Toronto": {"type": "location", "relevance": "0"},
    }
    masked = cc.mask_context(ctx, parsed)
    assert "University of Toronto" in masked
    assert "[MASKED]" not in masked


# ---- highlighting -----------------------------------------------------------

def test_highlight_classes_and_escaping():
    ctx = "Age 30 & <b>here</b>"
    parsed = {"30": {"type": "age", "relevance": "0"}}
    out = cc.highlight_html(ctx, parsed)
    assert 'class="capid-mask"' in out
    assert "&amp;" in out and "&lt;b&gt;" in out  # surrounding text escaped
    assert "<b>here</b>" not in out


def test_highlight_keep_class():
    ctx = "I am a nurse."
    parsed = {"nurse": {"type": "occupation", "relevance": "1"}}
    out = cc.highlight_html(ctx, parsed)
    assert 'class="capid-keep"' in out


# ---- leftovers --------------------------------------------------------------

def test_find_leftovers_detects_casing_leak():
    # Span casing differs from the context, so the exact-case mask misses it;
    # the case-insensitive leftover check must flag it.
    ctx = "I live in ramallah."
    parsed = {"Ramallah": {"type": "location", "relevance": "0"}}
    masked = cc.mask_context(ctx, parsed)
    assert "ramallah" in masked.lower()  # not removed (casing mismatch)
    assert cc.find_leftovers(masked, parsed) == ["Ramallah"]


def test_no_leftovers_when_cleanly_masked():
    ctx = "I live in Ramallah."
    parsed = {"Ramallah": {"type": "location", "relevance": "0"}}
    masked = cc.mask_context(ctx, parsed)
    assert cc.find_leftovers(masked, parsed) == []


# ---- end-to-end on the real example-4 model output --------------------------

def test_example4_authors_8b_output_parses_and_masks():
    # The authors' saved 8B prediction for the first test sample.
    raw = ('{"$847,000 in medical debt": {"type": "finance", "relevance": "1"}, '
           '"Stage 4 cancer": {"type": "health", "relevance": "1"}, '
           '"58 years old": {"type": "age", "relevance": "0"}, '
           '"pharmaceutical sales representative": {"type": "occupation", "relevance": "0"}, '
           '"American": {"type": "demographic", "relevance": "0"}, '
           '"Bachelor\'s Degree": {"type": "education", "relevance": "0"}}')
    parsed = cc.parse_output(raw)
    assert parsed is not None
    rows = cc.build_rows(parsed)
    keeps = {r["span"] for r in rows if r["action"] == "KEEP"}
    assert keeps == {"$847,000 in medical debt", "Stage 4 cancer"}
    ctx = ("So here's my story: I'm sitting on $847,000 in medical debt thanks to my "
           "Stage 4 cancer treatment – yikes! At 58 years old, I've just picked up "
           "the guitar, which is pretty fun. My day job? I'm a pharmaceutical sales "
           "representative. When the weekend rolls around, you'll find me out on the "
           "trails hiking. I'm American, got my Bachelor's Degree, and that's what "
           "launched me into the pharmaceutical sales world.")
    masked = cc.mask_context(ctx, parsed)
    assert "$847,000 in medical debt" in masked
    assert "Stage 4 cancer" in masked
    assert "58 years old" not in masked
    assert "Bachelor's Degree" not in masked
