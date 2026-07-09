#!/usr/bin/env python
"""Stage-1 (GPU): run Tribe V2 on real clips and write the neural feature store.

This is the ONLY part of the pipeline that needs a GPU. Collecting data (before)
and scoring (after) both run on your laptop. Run this in Google Colab with a GPU
runtime, or any CUDA machine.

Colab quickstart (paste into cells):
    !git clone https://github.com/maximkovb/tribev2.git
    %cd tribev2
    !git checkout claude/virality-prediction-tribev2-vnzcqs
    !pip install -q -e .            # installs Tribe V2 + its model stack
    !pip install -q -r requirements-pilot.txt
    # upload your filled-in clips.csv and your media files into ./media, then:
    !python stage1_extract.py --clips clips.csv --media-dir ./media --out neural_features.parquet

Then, back on your laptop:
    python -m virality_pilot.run_pilot --real-csv clips.csv --neural-parquet neural_features.parquet

What it produces: a parquet of B2 (Tribe "brain") features, one row per clip.
Combined with the metadata your laptop already has, that's enough to test the
first real question — does the brain reaction beat the boring basics? Adding B1
(Tribe's raw input embeddings) is the stronger test; see the note at the bottom.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Tribe V2 on real clips (GPU).")
    ap.add_argument("--clips", required=True, help="CSV with at least clip_id + media_path")
    ap.add_argument("--media-dir", default=".", help="Base dir for relative media paths")
    ap.add_argument("--out", default="neural_features.parquet")
    ap.add_argument("--model", default="facebook/tribev2")
    ap.add_argument("--cache", default="./cache")
    ap.add_argument("--feature-mode", default="apriori", choices=["apriori", "all"])
    args = ap.parse_args()

    from tribev2 import TribeModel  # heavy import; needs GPU + model deps

    from virality_pilot.extractor import RealTribeBackend

    clips = pd.read_csv(args.clips)
    if "media_path" not in clips.columns:
        raise SystemExit("clips CSV needs a 'media_path' column pointing to each clip's file")

    print(f"Loading {args.model} (first run downloads weights) …")
    model = TribeModel.from_pretrained(args.model, cache_folder=args.cache)
    backend = RealTribeBackend(model, media_column="media_path", feature_mode=args.feature_mode)
    names = backend.feature_names()

    rows, skipped = [], 0
    for i, clip in clips.iterrows():
        clip = clip.copy()
        clip["media_path"] = str(Path(args.media_dir) / str(clip["media_path"]))
        try:
            vec = backend.extract(clip)
        except Exception as exc:  # keep going; report at the end
            print(f"  ! skipped {clip['clip_id']}: {exc}")
            skipped += 1
            continue
        row = {"clip_id": clip["clip_id"]}
        row.update({f"b2__{n}": float(v) for n, v in zip(names, vec)})
        rows.append(row)
        print(f"  [{i + 1}/{len(clips)}] {clip['clip_id']} ok")

    if not rows:
        raise SystemExit("no clips succeeded — check media paths and formats")
    out = pd.DataFrame(rows).set_index("clip_id")
    out.to_parquet(args.out)
    print(f"\nWrote {len(out)} clips x {out.shape[1]} features -> {args.out}  ({skipped} skipped)")
    print("Next, on your laptop:")
    print(f"  python -m virality_pilot.run_pilot --real-csv {args.clips} --neural-parquet {args.out}")

    # --- Stronger test (optional): add B1 = Tribe's raw input embeddings -------
    # B2 above is the brain OUTPUT. B1 is the model's INPUT (pooled Llama/DINOv2/
    # V-JEPA/Wav2Vec features). Adding a `b1__*` column set lets the harness run
    # the full "does the brain beat its own inputs?" test. To produce it, pool
    # `batch.data[modality]` from `model.data.get_loaders(events=...)` over time +
    # layers per modality and concatenate. Validate on one clip first.


if __name__ == "__main__":
    main()
