# CAPID replication: the authors' code, run from scratch

This repository reproduces the main results of **CAPID** (Context-Aware PII Detection), a small
local model that labels each piece of personal information in a prompt with its type and with
whether the question needs it, so that the unneeded items can be masked before the prompt is sent
to a cloud LLM:

> M. Ponomarenko, S. Abedini, M. Shafieinejad, D. B. Emerson, S. Mohapatra and X. He,
> "CAPID: Context-Aware PII Detection for Question-Answering Systems," in *Proc. 19th Conf. EACL
> (Vol. 4: Student Research Workshop)*, Rabat, Morocco, 2026, pp. 320–331.
> doi: [10.18653/v1/2026.eacl-srw.23](https://doi.org/10.18653/v1/2026.eacl-srw.23)

It is the baseline replication of the research project *"Context-Aware, Morphology-Preserving
Masking of Arabic Personal Data for Cloud LLMs"* (Birzeit University, 2026).

**Nothing from CAPID is copied here.** The notebooks clone the authors' repository
([MariaPonomarenko38/CAPID](https://github.com/MariaPonomarenko38/CAPID), MIT licence) at commit
`e14c93d`, install its pinned packages, and download the released adapter
[`ponoma16/capid-llama8b-lora`](https://huggingface.co/ponoma16/capid-llama8b-lora) from Hugging Face.

## Results

Full run on Kaggle, one NVIDIA Tesla T4, 2 h 29 min
([notebook](https://www.kaggle.com/code/nasershanti/capid-kaggle-full-run), Version 2).
Scores come from the authors' own `evaluation.py`; *Leak* is ours (see below).

| Set | Source | Span F1 | Type acc. | Relevance acc. | Leak |
|---|---|---:|---:|---:|---:|
| Test (200) | Paper, 8B | 0.9603 | 0.9674 | 0.9306 | – |
| | Authors' saved predictions, 8B | 0.9608 | 0.9674 | 0.9306 | 8.0% |
| | **Our run, released 8B** | **0.9618** | **0.9717** | **0.9336** | **7.7%** |
| | Paper, 3B (printed row = copy of the 8B row) | 0.9608 | 0.9674 | 0.9306 | – |
| | Authors' saved predictions, 3B | 0.9535 | 0.9580 | 0.9079 | 10.6% |
| | **Our run, 3B re-trained from scratch** | **0.9551** | **0.9690** | **0.9318** | **8.1%** |
| Reddit (150) | Paper, 8B | 0.8159 | 0.8606 | 0.7994 | – |
| | Authors' saved predictions, 8B | 0.8159 | 0.8606 | 0.7994 | 37.0% |
| | **Our run, released 8B** | **0.8038** | **0.8456** | **0.7795** | **39.4%** |
| | Paper, 3B | 0.7973 | 0.8366 | 0.7195 | – |
| | Authors' saved predictions, 3B | 0.7973 | 0.8366 | 0.7195 | 38.1% |
| | **Our run, 3B re-trained from scratch** | **0.7584** | **0.8071** | **0.6700** | **42.5%** |

![Published values, the authors' saved predictions and our runs](assets/fig_replication_run.png)

What the numbers show:

- **The released 8B model reproduces the paper on the test set.** Our output is identical to the
  authors' saved output in 188 of 200 samples, and three runs (Colab and two on Kaggle) gave exactly
  the same numbers (greedy decoding).
- **On Reddit it is about 1–2 points lower** (identical output in 113 of 150). The cause is not traced yet.
- **The paper's 3B test row is a copy of its 8B row**: all eight values equal the 8B prediction file.
  Compare a 3B run with the authors' saved 3B file instead.
- **Re-training is not repeatable bit for bit on a GPU**: a second 3B training gave Reddit span F1
  0.7751 and relevance 0.6825 (test 0.9558 / 0.9308).
- **Leak** (not in the paper): the share of gold low-relevance items whose text is still in the
  context after the spans the model labels low are replaced by `[MASKED]`, i.e. what would still
  reach the cloud model. It grows from about 8% on synthetic text to about 37–42% on Reddit.

Full tables: [`results/kaggle_results_2026-11-30.md`](results/kaggle_results_2026-11-30.md).
Re-scoring of every released prediction file against the paper's Tables 1–4 (92 of 102 cells of
Tables 2–3 match to four decimals): [`results/reproduced_vs_published.md`](results/reproduced_vs_published.md).

## The two changes we made, and why

Everything else is the authors' code and settings (LoRA rank 32, alpha 32, dropout 0.05, effective
batch 8, 2 epochs = 528 steps, learning rate 2e-4, 8-bit AdamW, seed 3407, greedy decoding,
at most 2,048 new tokens).

1. **Batch size 1 at prediction time** (`predict_bs1.py`). With their batch of 4, shorter prompts are
   left-padded, and on a T4 the padded samples came out wrong: in a 10-sample pilot, 3/3 unpadded vs
   0/7 padded test samples matched the authors' saved output (Reddit 4/4 vs 1/6), and span F1 fell to
   0.54. With batch 1, 9 of 10 matched on each set. See [`notebooks/pilot_runs/`](notebooks/pilot_runs/).
2. **A stopping rule for the re-trained 3B model** (`predict_bs1_json.py`). It writes the right JSON
   and then keeps generating until the 2,048-token limit, because the training text ends with
   Llama's end-of-turn token while the base model stops only at end-of-text. Generation now stops when
   the first JSON object closes, which is where their own parser cuts the output, so the scored labels
   do not change.

The 3B base model is an **assumption**: the paper says only "Llama-3.2-3B"; we used
`unsloth/Llama-3.2-3B-bnb-4bit` (the released 8B adapter sits on the base, non-instruct, 4-bit 8B model).

[`patches/make_predict_variants.py`](patches/make_predict_variants.py) makes both files from their
`predict.py`; the exact differences are in [`patches/predict_bs1.diff`](patches/predict_bs1.diff)
(one line) and [`patches/predict_bs1_json.diff`](patches/predict_bs1_json.diff).

## Reproduce

**On Kaggle (GPU, about 2.5 h):**

1. Open [`notebooks/CAPID_kaggle_full_run.ipynb`](notebooks/CAPID_kaggle_full_run.ipynb) on Kaggle
   (*Create → New Notebook → File → Import Notebook*), or copy the public Kaggle notebook.
2. *Session options*: Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account).
3. *Save Version → Save & Run All (Commit)*. Set `QUICK_TEST = True` in the first cell for a
   10-sample check first.
4. The tables are written to `CAPID_runs/results_tables.md` in the version's *Output* tab.

**On Colab:** [`notebooks/CAPID_colab_run_v3.ipynb`](notebooks/CAPID_colab_run_v3.ipynb) does the same
and keeps its outputs on Google Drive, so a run that stops can resume.

**Re-score the released predictions on a CPU (seconds, no GPU):**

```bash
git clone https://github.com/MariaPonomarenko38/CAPID.git CAPID
git -C CAPID checkout e14c93d
bash scoring/make_all.sh
```

Python 3.10+ with NumPy and Matplotlib (tested with Python 3.10.5, NumPy 1.26.4, Matplotlib 3.9.1).
The only randomness is the bootstrap for confidence intervals (2,000 resamples, seed 42).

## Live demo

A small chat-style web page (in [`demo/`](demo/)) that runs the released 8B model the same way
the results above were produced: you type a **context** and a **question**, and it shows the
detected PII spans highlighted (blue = kept, yellow = masked), a label table, the masked text
`C'` that would be sent to a cloud LLM, the raw model JSON, and warnings. Previous queries stay
above like a chat, and example buttons fill in prepared cases.

**Launch on Colab (T4):** open
[`notebooks/CAPID_demo_colab.ipynb`](notebooks/CAPID_demo_colab.ipynb), set
`Runtime → Change runtime type → T4 GPU`, and `Run all`. The notebook clones this repo and the
authors' repo at the pinned commit, installs the dependencies, runs the CPU tests, loads
`ponoma16/capid-llama8b-lora` (public — no token needed), fills `demo/cached_outputs.json`, and
prints a **public Gradio share link** to open on the projector.

**Three modes** (dropdown in the page, or the `CAPID_MODE` env var):

| Mode | What it does | GPU |
|---|---|---|
| `live` | the real model, one sample at a time (batch 1, no padding), greedy, stop at first closed JSON | yes |
| `cached` | prepared examples answered from `demo/cached_outputs.json`; other inputs show "live model not loaded" | no |
| `mock` | fake but well-formed JSON, for building the UI on a laptop | no |

The model settings match the two changes documented above: **batch size 1** and the
**first-JSON-done stopping rule**. The prompt (`INSTRUCTION`, `ALPACA_PROMPT`) is copied verbatim
from the authors' `instructions.py` at the pinned commit, including its training-time typos.

**Develop / test on a laptop (no GPU):**

```bash
pip install -r demo/requirements.txt
python -m pytest demo/tests/ -q          # CPU-only tests for the core logic
CAPID_MODE=mock python demo/app.py       # the UI with fake outputs
```

<!-- Screenshot placeholder: add assets/capid_demo_screenshot.png after the first Colab run. -->
![CAPID demo page (placeholder — add a screenshot after the first run)](assets/capid_demo_screenshot.png)

## Files

```
demo/                              chat-style web demo (see "Live demo" above)
  capid_core.py                    pure-Python logic: prompt, JSON parse, mask, highlight (no GPU)
  model.py                         loads the 8B model, predict(context, question) -> (raw, seconds)
  app.py                           Gradio UI (modes: live / cached / mock)
  examples.json, cached_outputs.json, tests/test_core.py
notebooks/
  CAPID_kaggle_full_run.ipynb      full run on Kaggle: released 8B, 3B re-trained, scoring, tables
  CAPID_colab_run_v3.ipynb         the same on Colab (outputs on Google Drive)
  CAPID_demo_colab.ipynb           launches the live demo on a T4 and prints a public link
  pilot_runs/                      10-sample Colab pilots with outputs: batch 4 (21 Nov) and batch 1 (29 Nov)
patches/
  make_predict_variants.py         makes predict_bs1.py and predict_bs1_json.py from their predict.py
  predict_bs1.diff, predict_bs1_json.diff
scoring/
  scoring_cell.py                  our scorer used in the notebooks (+ leakage)
  recompute_tables.py              re-scores every released prediction file, Tables 1-4, leakage, CIs
  make_figures.py, make_all.sh
results/
  kaggle_results_2026-11-30.md     our runs vs the paper vs the authors' saved predictions
  reproduced_vs_published.md       cell-by-cell comparison with the paper's Tables 1-4
  results.json
figures/
  make_replication_figure.py       draws fig_replication_run.pdf from the numbers above
assets/                            images used in this README
```

## Licence and credit

Our files are under the [MIT licence](LICENSE). CAPID's code, data, predictions and adapter belong to
their authors (MIT licence) and are not included; please cite the CAPID paper above if you use them.
