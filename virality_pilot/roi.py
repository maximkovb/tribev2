"""Reduce a raw (T, n_vertices) brain-response array to an ROI feature vector.

This is the spatial+temporal reduction step of Stage-2A.  It is shared by both
extractor backends: the *mock* backend feeds it a synthetic ``(T, V)`` array,
while the *real* backend would feed it Tribe's ``predict()`` output (after
projecting to the same ROIs via ``summarize_by_roi``).
"""

from __future__ import annotations

import numpy as np

from .config import TEMPORAL_STATS, Roi, roi_atlas


def roi_timecourses(raw: np.ndarray, atlas: list[Roi] | None = None) -> dict[str, np.ndarray]:
    """Average vertices within each ROI -> one timecourse per ROI.

    Parameters
    ----------
    raw : np.ndarray
        Brain response of shape ``(n_timesteps, n_vertices)``.
    """
    atlas = atlas or roi_atlas()
    if raw.ndim != 2:
        raise ValueError(f"expected (T, V) array, got shape {raw.shape}")
    return {roi.name: raw[:, roi.start : roi.stop].mean(axis=1) for roi in atlas}


def temporal_stats(timecourse: np.ndarray) -> dict[str, float]:
    """Summarise a 1-D ROI timecourse into the configured temporal features."""
    tc = np.asarray(timecourse, dtype=np.float64)
    t = tc.shape[0]
    out: dict[str, float] = {}
    for stat in TEMPORAL_STATS:
        if stat == "mean":
            out[stat] = float(tc.mean())
        elif stat == "std":
            out[stat] = float(tc.std())
        elif stat == "range":
            out[stat] = float(tc.max() - tc.min())
        elif stat == "slope":
            if t < 2:
                out[stat] = 0.0
            else:
                x = np.arange(t, dtype=np.float64)
                out[stat] = float(np.polyfit(x, tc, 1)[0])
        else:  # pragma: no cover - guarded by config
            raise ValueError(f"unknown temporal stat: {stat}")
    return out


def reduce_to_features(raw: np.ndarray, atlas: list[Roi] | None = None) -> np.ndarray:
    """Full reduction: ``(T, V)`` -> flat feature vector in atlas order.

    The ordering matches :func:`virality_pilot.config.feature_names`.
    """
    atlas = atlas or roi_atlas()
    tcs = roi_timecourses(raw, atlas)
    values: list[float] = []
    for roi in atlas:
        stats = temporal_stats(tcs[roi.name])
        values.extend(stats[s] for s in TEMPORAL_STATS)
    return np.asarray(values, dtype=np.float64)
