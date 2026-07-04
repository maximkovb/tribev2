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

## Going real (on a GPU)

1. Implement `RealTribeBackend.predict_raw()` (see its docstring) using
   `TribeModel.from_pretrained("facebook/tribev2")` → `get_events_dataframe` →
   `predict`.
2. Route `predict()` output through `tribev2.utils.summarize_by_roi` to match
   the a-priori ROI set exactly (and the subcortical mask for NAcc/amygdala/
   hippocampus — note the released checkpoint is cortical-only).
3. Swap `--backend real`, point the clips table at real media files + real
   engagement labels, and the same report prints on real data.

> Not a virality predictor on its own — Tribe outputs a *simulated brain*, and
> this harness tests whether that simulated signal carries real, incremental
> information about content performance. See the design doc for the full
> protocol, confounds, and phased plan (including conversion/marketing metrics
> as the hard-gated final tier).
