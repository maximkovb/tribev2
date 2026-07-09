"""The frozen feature store: clip_id -> {B0, B1, B2} vectors + label.

The whole point of the store is the compute split from the design doc: the
GPU-only Stage-1 writes B2 here once; every downstream re-analysis (baselines,
CV, stats) then reads this parquet and runs on CPU in seconds.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .extractor import TribeFeatureExtractor
from .features import build_b0, build_b1

logger = logging.getLogger(__name__)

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


def assemble_real_store(
    clips: pd.DataFrame, neural_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Build a feature store from a real ``clips`` table (from ``collect``).

    B0 (metadata) is computed here on the CPU. The neural blocks (``b1__*`` /
    ``b2__*``) come from ``neural_df`` — the parquet written by the GPU Stage-1
    job, indexed by (or containing) ``clip_id``. Pass ``neural_df=None`` to get a
    metadata-only store (the GPU-free first baseline on real content).
    """
    b0, b0_names = build_b0(clips)
    base = pd.DataFrame(
        {
            "clip_id": clips["clip_id"].to_numpy(),
            "creator_id": clips["creator_id"].to_numpy(),
            "y": clips["y"].to_numpy(dtype=np.float64),
        }
    )
    for j, name in enumerate(b0_names):
        base[f"b0__{name}"] = b0[:, j]
    base = base.set_index("clip_id")

    if neural_df is None:
        return base

    neural = neural_df.copy()
    if "clip_id" in neural.columns:
        neural = neural.set_index("clip_id")
    cols = [c for c in neural.columns if c.startswith(("b1__", "b2__"))]
    if not cols:
        raise ValueError("neural_df has no b1__/b2__ columns")
    joined = base.join(neural[cols], how="inner")
    dropped = len(base) - len(joined)
    if dropped:
        logger.warning("%d clips had no neural features and were dropped", dropped)
    if joined.empty:
        raise ValueError("no clips matched between metadata and neural features (check clip_id)")
    return joined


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
