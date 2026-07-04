"""Turn a table of real content + real engagement into the pilot's clip table.

This is the on-ramp for real data. You bring a spreadsheet/CSV (or DataFrame)
of videos with their public stats; this normalises it into the exact columns
the rest of the harness expects, and — crucially — builds the label the way the
design doc requires:

* **rates, not raw counts** (likes/views, shares/views, …) so you measure the
  content's pull, not how many people the platform happened to show it to;
* **log-transformed**, because engagement is heavy-tailed.

No GPU and no model needed — this runs on a laptop. The output `clips` table can
then be (a) analysed with the metadata-only baseline immediately, or (b) sent to
the GPU Stage-1 job to add the Tribe brain features.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Engagement columns we know how to turn into a per-view rate, in the priority
# order used to pick a default primary label.
ENGAGEMENT_COLUMNS = ["shares", "saves", "likes", "comments"]

REQUIRED = ["clip_id", "creator_id", "views"]


def _warn_fill(series: pd.Series, name: str, default: float) -> pd.Series:
    """Fill missing values with a default (median if any present) and warn."""
    if series.isna().all():
        logger.warning("column %r is entirely missing; filling with %s", name, default)
        return pd.Series(np.full(len(series), default), index=series.index)
    if series.isna().any():
        fill = float(series.median())
        logger.warning("column %r has gaps; filling %d rows with median=%.3g",
                       name, int(series.isna().sum()), fill)
        return series.fillna(fill)
    return series


def ingest_dataframe(
    df: pd.DataFrame,
    primary_metric: str | None = None,
    min_views: int = 100,
    eps: float = 1e-6,
    dedup: bool = True,
) -> pd.DataFrame:
    """Normalise a raw content table into the standardised ``clips`` table.

    Recognised input columns (only ``clip_id``, ``creator_id``, ``views`` are
    required):

    ==================  ==================================================
    clip_id, creator_id identity (creator_id powers the within-creator design)
    views               exposure denominator for every rate
    shares/saves/likes/comments   any subset; each becomes a per-view rate
    followers           reach control (kept as a metadata feature)
    length_s            clip duration in seconds
    post_time           parseable timestamp; used to derive post_hour
    post_hour           0-23 (used directly if post_time absent)
    topic               free-text/category; factorised to topic_id
    media_path/media_url  where the video lives (needed later, for Stage-1)
    ==================  ==================================================

    Returns a DataFrame with: ``clip_id, creator_id, followers, length_s,
    post_hour, topic_id, media_path, y`` plus the component ``*_rate`` columns
    and the label metric used.
    """
    df = df.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {missing}. Have: {list(df.columns)}")

    if dedup and df["clip_id"].duplicated().any():
        n = int(df["clip_id"].duplicated().sum())
        logger.warning("dropping %d duplicate clip_id rows", n)
        df = df.drop_duplicates(subset="clip_id", keep="first")

    df["views"] = pd.to_numeric(df["views"], errors="coerce")
    before = len(df)
    df = df[df["views"].fillna(0) >= max(1, min_views)]
    if len(df) < before:
        logger.warning("dropped %d rows with views < %d", before - len(df), min_views)
    if df.empty:
        raise ValueError("no rows left after view filtering; lower min_views?")

    # --- engagement rates -------------------------------------------------
    rate_cols: list[str] = []
    for col in ENGAGEMENT_COLUMNS:
        if col in df.columns:
            counts = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            df[f"{col}_rate"] = counts / df["views"]
            rate_cols.append(f"{col}_rate")
    if not rate_cols:
        raise ValueError(
            f"need at least one engagement column from {ENGAGEMENT_COLUMNS} to build a label"
        )

    if primary_metric is None:
        primary_metric = rate_cols[0]  # highest-priority available (shares > … > comments)
    elif primary_metric not in rate_cols:
        raise ValueError(f"primary_metric {primary_metric!r} not available; have {rate_cols}")
    logger.info("primary label = log(%s + %g)", primary_metric, eps)
    df["y"] = np.log(df[primary_metric].to_numpy(dtype=np.float64) + eps)
    df["label_metric"] = primary_metric

    # --- metadata ---------------------------------------------------------
    df["followers"] = _warn_fill(
        pd.to_numeric(df.get("followers", np.nan), errors="coerce"), "followers", 1.0
    )
    df["length_s"] = _warn_fill(
        pd.to_numeric(df.get("length_s", np.nan), errors="coerce"), "length_s", 60.0
    )

    if "post_hour" in df.columns:
        df["post_hour"] = pd.to_numeric(df["post_hour"], errors="coerce").fillna(12).astype(int)
    elif "post_time" in df.columns:
        df["post_hour"] = pd.to_datetime(df["post_time"], errors="coerce").dt.hour.fillna(12).astype(int)
    else:
        logger.warning("no post_hour/post_time; defaulting post_hour=12")
        df["post_hour"] = 12

    if "topic" in df.columns:
        df["topic_id"] = pd.factorize(df["topic"].astype("string").fillna("unknown"))[0]
    elif "topic_id" in df.columns:
        df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").fillna(0).astype(int)
    else:
        df["topic_id"] = 0

    if "media_path" not in df.columns and "media_url" in df.columns:
        df["media_path"] = df["media_url"]
    elif "media_path" not in df.columns:
        df["media_path"] = pd.NA

    keep = [
        "clip_id", "creator_id", "followers", "length_s", "post_hour",
        "topic_id", "media_path", "y", "label_metric", *rate_cols,
    ]
    out = df[keep].reset_index(drop=True)
    logger.info("ingested %d clips across %d creators", len(out), out["creator_id"].nunique())
    return out


def ingest_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read a CSV and run :func:`ingest_dataframe`."""
    return ingest_dataframe(pd.read_csv(path), **kwargs)


def write_template_csv(path: str | Path) -> Path:
    """Write an example CSV showing the columns to collect."""
    path = Path(path)
    example = pd.DataFrame(
        [
            {"clip_id": "vid001", "creator_id": "channelA", "media_url": "https://…/vid001.mp4",
             "views": 12000, "likes": 900, "comments": 45, "shares": 60, "saves": 30,
             "followers": 50000, "length_s": 45, "post_time": "2026-01-05 18:30", "topic": "comedy"},
            {"clip_id": "vid002", "creator_id": "channelA", "media_url": "https://…/vid002.mp4",
             "views": 8000, "likes": 400, "comments": 20, "shares": 15, "saves": 10,
             "followers": 50000, "length_s": 62, "post_time": "2026-01-07 12:00", "topic": "comedy"},
            {"clip_id": "vid003", "creator_id": "channelB", "media_url": "https://…/vid003.mp4",
             "views": 250000, "likes": 30000, "comments": 1200, "shares": 5000, "saves": 4000,
             "followers": 800000, "length_s": 30, "post_time": "2026-01-06 09:15", "topic": "dance"},
        ]
    )
    example.to_csv(path, index=False)
    return path
