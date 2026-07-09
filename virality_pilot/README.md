# Stage-2 Virality Pilot (mock-first)

A CPU-only scaffold that validates the [experiment design](../docs/tribe_stage2_experiment_design.md)'s
inferential machinery **before** you spend anything on GPU inference or data
collection. It implements the design's §14 "minimal first step".

## What it does

```
synthetic clips ─▶ B0 metadata        ┐
                   B1 raw embeddings   ├─▶ feature store (parquet) ─▶ grouped-by-creator CV
Tribe extractor ─▶ B2 neural features  ┘                              ─▶ ΔSpearman(B3 − B0+B1) + CI
                                                                      ─▶ within-creator permutation test
```

It prints the **one number** from the design doc: the incremental ΔSpearman of
the neural block over metadata + embeddings. That number is what tells you
whether building the expensive (GPU) version is worth it.

## The compute split (why this is mock-first)

Tribe V2 Stage-1 needs a GPU. Everything here is CPU. So the harness ships two
extractor backends behind one interface (`virality_pilot/extractor.py`):

| Backend | Needs GPU? | Purpose |
|---|---|---|
| `mock` (default) | no | Renders correctly-shaped brain arrays with *known* injected signal, so you can validate the statistics on any machine. |
| `real` (stub) | yes | Thin adapter to `TribeModel.predict()`. Fill in 3 lines on Colab/GPU; nothing downstream changes. |

## Run it

```bash
pip install -r requirements-pilot.txt

# signal present: neural block carries unique info -> should clear the bar
python -m virality_pilot.run_pilot --signal-strength 0.7 --b2-unique-signal 0.5

# null: no content signal -> nothing should beat chance
python -m virality_pilot.run_pilot --signal-strength 0.0

pytest tests/ -q
```

## The synthetic knobs (and what a correct pipeline must show)

| Knob | Meaning | Expected result |
|---|---|---|
| `--signal-strength 0` | label is pure distribution + noise | nothing beats chance; ΔSpearman CI includes 0 |
| `--b2-unique-signal 0` | neural block shares all its signal with embeddings | ΔSpearman ≈ 0 (brain redundant with its inputs) |
| `--b2-unique-signal 0.5` | half the signal is unique to the brain | ΔSpearman CI excludes 0 (the "real bar" passes) |

This is the point of a synthetic validator: you know ground truth, so you can
confirm the harness *detects signal when present* and *reports a null when it
isn't* — before trusting it on real data.

## Going real (three steps, one needs a GPU)

The work splits by what needs a GPU. Your laptop does steps 1 and 3.

**1. Collect (laptop).** Make a spreadsheet of real clips + public stats and
normalise it into the clip table (rates, not counts):

```python
from virality_pilot.collect import write_template_csv, ingest_csv
write_template_csv("clips_template.csv")      # shows the columns to fill in
clips = ingest_csv("clips.csv")               # -> standardised clip table + label
```

You can already get a real result with **no GPU** — the metadata-only baseline
("do the boring basics predict engagement?"):

```bash
python -m virality_pilot.run_pilot --real-csv clips.csv
```

**2. Extract brain features (GPU — Colab).** Easiest path is the
[one-click Colab notebook](../notebooks/tribe_stage1_colab.ipynb) — open it in
Colab straight from GitHub and run the cells top to bottom:

```
https://colab.research.google.com/github/maximkovb/tribev2/blob/claude/virality-prediction-tribev2-vnzcqs/notebooks/tribe_stage1_colab.ipynb
```

It installs the stack, signs you into Hugging Face (Tribe's text encoder,
Llama-3.2-3B, is gated), takes either an uploaded `clips.csv` + media or a list
of YouTube URLs, writes `neural_features.parquet`, and can score it on the spot.

The scriptable equivalent is `stage1_extract.py` (see its header for the Colab
commands). Both use `RealTribeBackend`, which calls the documented
`TribeModel.from_pretrained("facebook/tribev2")` → `get_events_dataframe` →
`predict`. For anatomically-labelled a-priori ROIs, reduce `predict()`'s output
with `tribev2.utils.summarize_by_roi` (and the subcortical mask for
NAcc/amygdala/hippocampus — the released checkpoint is cortical-only).

**3. Score (laptop).** Bring the parquet back and run the full test:

```bash
python -m virality_pilot.run_pilot --real-csv clips.csv --neural-parquet neural_features.parquet
```

The evaluator adapts to whichever feature blocks are present: `b0` only →
metadata baseline; `b0`+`b2` → does the brain beat the basics; `b0`+`b1`+`b2` →
the full "does the brain beat its own inputs?" headline.

> Not a virality predictor on its own — Tribe outputs a *simulated brain*, and
> this harness tests whether that simulated signal carries real, incremental
> information about content performance. See the design doc for the full
> protocol, confounds, and phased plan (including conversion/marketing metrics
> as the hard-gated final tier).
