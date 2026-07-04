"""End-to-end Stage-2 pilot: generate -> extract -> store -> evaluate -> report.

CPU-only with the default ``mock`` backend. This is the design doc's §14
"minimal first step": it prints the one number that tells you whether the
expensive (GPU) version is worth building — the incremental ΔSpearman of the
neural block over metadata+embeddings.

    python -m virality_pilot.run_pilot --signal-strength 0.7 --b2-unique-signal 0.5
    python -m virality_pilot.run_pilot --signal-strength 0.0   # null run
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .datasets import generate_synthetic_dataset
from .evaluation import PilotResult, evaluate, format_report
from .extractor import get_extractor
from .feature_store import (
    assemble_real_store,
    build_feature_store,
    read_feature_store,
    write_feature_store,
)


def run(
    n_creators: int = 20,
    clips_per_creator: int = 15,
    signal_strength: float = 0.7,
    b2_unique_signal: float = 0.5,
    label_noise: float = 0.7,
    seed: int = 0,
    backend: str = "mock",
    b1_dim: int = 32,
    n_splits: int = 5,
    n_boot: int = 1000,
    n_perm: int = 200,
    store_path: str | Path | None = None,
) -> PilotResult:
    clips = generate_synthetic_dataset(
        n_creators=n_creators,
        clips_per_creator=clips_per_creator,
        signal_strength=signal_strength,
        b2_unique_signal=b2_unique_signal,
        label_noise=label_noise,
        seed=seed,
    )
    extractor = get_extractor(backend, base_seed=seed)
    store = build_feature_store(clips, extractor, b1_dim=b1_dim, seed=seed)

    if store_path is not None:  # exercise the parquet round-trip
        write_feature_store(store, store_path)
        store = read_feature_store(store_path)

    knobs = {
        "backend": backend,
        "signal_strength": signal_strength,
        "b2_unique_signal": b2_unique_signal,
        "label_noise": label_noise,
        "seed": seed,
    }
    return evaluate(
        store, knobs, n_splits=n_splits, n_boot=n_boot, n_perm=n_perm, seed=seed
    )


def run_real(
    clips,
    neural_path: str | Path | None = None,
    n_splits: int = 5,
    n_boot: int = 1000,
    n_perm: int = 200,
    seed: int = 0,
    label_metric: str | None = None,
) -> PilotResult:
    """Run the pilot on **real** content.

    ``clips`` is a CSV path or DataFrame (raw, or already run through
    ``collect.ingest_*``). ``neural_path`` points at the parquet of Tribe
    features written by the GPU Stage-1 job; omit it for the GPU-free
    metadata-only baseline.
    """
    if isinstance(clips, (str, Path)):
        from .collect import ingest_csv

        clips = ingest_csv(clips, primary_metric=label_metric)
    elif "y" not in clips.columns:
        from .collect import ingest_dataframe

        clips = ingest_dataframe(clips, primary_metric=label_metric)

    n_creators = int(clips["creator_id"].nunique())
    if n_creators < 2:
        raise ValueError(
            f"need >=2 creators for grouped cross-validation, got {n_creators}. "
            "Collect content from multiple creators."
        )
    n_splits = min(n_splits, n_creators)

    neural_df = read_feature_store(neural_path) if neural_path else None
    store = assemble_real_store(clips, neural_df)

    knobs = {"backend": "real" if neural_df is not None else "metadata-only"}
    if "label_metric" in clips.columns and len(clips):
        knobs["label"] = str(clips["label_metric"].iloc[0])
    return evaluate(store, knobs, n_splits=n_splits, n_boot=n_boot, n_perm=n_perm, seed=seed)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Tribe Stage-2 virality pilot (synthetic)")
    p.add_argument("--n-creators", type=int, default=20)
    p.add_argument("--clips-per-creator", type=int, default=15)
    p.add_argument("--signal-strength", type=float, default=0.7)
    p.add_argument("--b2-unique-signal", type=float, default=0.5)
    p.add_argument("--label-noise", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", choices=["mock", "real"], default="mock")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--store-path", type=str, default=None)
    # --- real-data mode ---
    p.add_argument("--real-csv", type=str, default=None,
                   help="Run on real content from this CSV (see collect.write_template_csv)")
    p.add_argument("--neural-parquet", type=str, default=None,
                   help="Tribe features from the GPU Stage-1 job; omit for metadata-only baseline")
    p.add_argument("--label-metric", type=str, default=None,
                   help="Which engagement rate to predict (e.g. shares_rate); default: best available")
    args = p.parse_args(argv)

    if args.real_csv:
        result = run_real(
            args.real_csv,
            neural_path=args.neural_parquet,
            n_splits=args.n_splits,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            seed=args.seed,
            label_metric=args.label_metric,
        )
    else:
        result = run(
            n_creators=args.n_creators,
            clips_per_creator=args.clips_per_creator,
            signal_strength=args.signal_strength,
            b2_unique_signal=args.b2_unique_signal,
            label_noise=args.label_noise,
            seed=args.seed,
            backend=args.backend,
            n_splits=args.n_splits,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            store_path=args.store_path,
        )
    print(format_report(result))


if __name__ == "__main__":
    main()
