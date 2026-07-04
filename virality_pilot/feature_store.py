"""The frozen feature store: clip_id -> {B0, B1, B2} vectors + label.

The whole point of the store is the compute split from the design doc: the
GPU-only Stage-1 writes B2 here once; every downstream re-analysis (baselines,
CV, stats) then reads this parquet and runs on CPU in seconds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .extractor import TribeFeatureExtractor
from .features import build_b0, build_b1

BLOCK_PREFIXES = ("b0", "b1", "b2")


def build_feature_store(
    clips: pd.DataFrame,
    extractor: TribeFeatureExtractor,
    b1_dim: int = 32,
    seed: int = 0,
) -> pd.DataFrame:
    """Assemble the full feature table (one row per clip)."""
    b0, b0_names = build_b0(clips)
    b1, b1_names = build_b1(clips, dim=b1_dim, seed=seed)
    b2 = np.vstack([extractor.extract(clip) for _, clip in clips.iterrows()])
    b2_names = extractor.feature_names()

    data = {"clip_id": clips["clip_id"].to_numpy(), "creator_id": clips["creator_id"].to_numpy()}
    if "y" in clips:
        data["y"] = clips["y"].to_numpy(dtype=np.float64)
    for prefix, X, names in [("b0", b0, b0_names), ("b1", b1, b1_names), ("b2", b2, b2_names)]:
        for j, name in enumerate(names):
            data[f"{prefix}__{name}"] = X[:, j]
    return pd.DataFrame(data).set_index("clip_id")


def write_feature_store(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return path


def read_feature_store(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def block_columns(df: pd.DataFrame, prefixes: list[str] | tuple[str, ...]) -> list[str]:
    """Columns belonging to the given block prefixes, in stored order."""
    wanted = tuple(f"{p}__" for p in prefixes)
    return [c for c in df.columns if c.startswith(wanted)]


def select_X(df: pd.DataFrame, prefixes: list[str] | tuple[str, ...]) -> np.ndarray:
    return df[block_columns(df, prefixes)].to_numpy(dtype=np.float64)
