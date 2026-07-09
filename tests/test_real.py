"""Tests for the real-content path: ingestion, store assembly, adaptive
evaluation, the real-data run, and the real backend's wiring (with a fake model
standing in for the GPU)."""

import numpy as np
import pandas as pd
import pytest

from virality_pilot.collect import ingest_dataframe
from virality_pilot.config import FSAVERAGE5_N_VERTICES, feature_names
from virality_pilot.extractor import RealTribeBackend
from virality_pilot.feature_store import assemble_real_store, block_columns
from virality_pilot.run_pilot import run_real


def make_raw_clips(n_creators=6, per=6, seed=0) -> pd.DataFrame:
    """A raw content table like a user would collect (counts, not rates)."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_creators):
        for j in range(per):
            views = int(rng.integers(500, 80_000))
            rows.append(
                dict(
                    clip_id=f"c{c}_v{j}",
                    creator_id=f"cr{c}",
                    media_path=f"c{c}_v{j}.mp4",
                    views=views,
                    likes=int(views * rng.uniform(0.01, 0.20)),
                    shares=int(views * rng.uniform(0.001, 0.05)),
                    comments=int(views * rng.uniform(0.001, 0.02)),
                    followers=int(rng.integers(1_000, 1_000_000)),
                    length_s=float(rng.uniform(15, 120)),
                    post_time="2026-01-05 14:00",
                    topic="comedy",
                )
            )
    return pd.DataFrame(rows)


# --- ingestion --------------------------------------------------------------

def test_ingest_builds_rate_label_and_columns():
    clips = ingest_dataframe(make_raw_clips(), min_views=0)
    for col in ("clip_id", "creator_id", "followers", "length_s", "post_hour", "topic_id", "y"):
        assert col in clips.columns
    # default primary metric is the highest-priority available: shares
    assert clips["label_metric"].iloc[0] == "shares_rate"
    assert np.isfinite(clips["y"]).all()
    assert clips["post_hour"].between(0, 23).all()


def test_ingest_requires_core_columns():
    with pytest.raises(ValueError):
        ingest_dataframe(pd.DataFrame({"clip_id": ["a"], "creator_id": ["x"]}))  # no views


def test_ingest_view_filter_and_dedup():
    raw = make_raw_clips(n_creators=2, per=3)
    raw.loc[0, "views"] = 5  # below default min_views
    raw = pd.concat([raw, raw.iloc[[1]]], ignore_index=True)  # duplicate clip_id
    clips = ingest_dataframe(raw, min_views=100)
    assert clips["clip_id"].is_unique
    assert (clips["clip_id"] != raw.loc[0, "clip_id"]).all()  # low-view row dropped


# --- store assembly ---------------------------------------------------------

def test_assemble_metadata_only_store():
    clips = ingest_dataframe(make_raw_clips(), min_views=0)
    store = assemble_real_store(clips, neural_df=None)
    assert block_columns(store, ["b0"])
    assert not block_columns(store, ["b2"])
    assert "y" in store.columns and store.index.name == "clip_id"


def test_assemble_store_joins_neural_features():
    clips = ingest_dataframe(make_raw_clips(), min_views=0)
    names = feature_names()
    neural = pd.DataFrame(
        np.random.default_rng(0).standard_normal((len(clips), len(names))),
        columns=[f"b2__{n}" for n in names],
    )
    neural["clip_id"] = clips["clip_id"].to_numpy()
    store = assemble_real_store(clips, neural)
    assert block_columns(store, ["b0"]) and block_columns(store, ["b2"])
    assert len(store) == len(clips)


# --- adaptive evaluation via run_real --------------------------------------

def test_run_real_metadata_only():
    """No neural features -> baseline-only result, no incremental headline."""
    r = run_real(make_raw_clips(seed=1), neural_path=None, n_boot=100, n_perm=20)
    assert r.headline_delta is None
    assert r.model_order == ["B0"]
    assert r.perm_model == "B0"
    assert any("baseline only" in line for line in r.verdict)


def test_run_real_with_neural(tmp_path):
    """b0 + b2 present -> headline compares the brain block against B0."""
    clips = ingest_dataframe(make_raw_clips(seed=2), min_views=0)
    names = feature_names()
    rng = np.random.default_rng(2)
    # inject a little real signal so the run exercises a positive-ish path
    signal = (clips["y"].to_numpy() - clips["y"].mean())[:, None]
    mat = rng.standard_normal((len(clips), len(names))) + 0.5 * signal
    neural = pd.DataFrame(mat, columns=[f"b2__{n}" for n in names])
    neural["clip_id"] = clips["clip_id"].to_numpy()
    path = tmp_path / "neural.parquet"
    neural.set_index("clip_id").to_parquet(path)

    r = run_real(clips, neural_path=path, n_boot=100, n_perm=20)
    assert r.headline_full == "B3" and r.headline_base == "B0"
    assert r.headline_delta is not None
    for name in ("B0", "B2", "B3"):
        assert name in r.per_model_spearman


def test_run_real_needs_multiple_creators():
    one = make_raw_clips(n_creators=1, per=8)
    with pytest.raises(ValueError):
        run_real(one)


# --- real backend wiring (fake model stands in for the GPU) -----------------

class _FakeTribeModel:
    """Mimics TribeModel's public surface with a correctly-shaped output."""

    def __init__(self):
        self.received = None

    def get_events_dataframe(self, **kwargs):
        self.received = kwargs
        return "EVENTS"

    def predict(self, events):
        assert events == "EVENTS"
        arr = np.random.default_rng(0).standard_normal((10, FSAVERAGE5_N_VERTICES))
        return arr, None


def test_real_backend_routes_media_and_reduces():
    model = _FakeTribeModel()
    backend = RealTribeBackend(model, media_column="media_path")
    clip = pd.Series({"clip_id": "x", "media_path": "some/clip.mp4"})

    vec = backend.extract(clip)
    assert vec.shape == (len(backend.feature_names()),)
    # a .mp4 must be routed to the video_path keyword
    assert "video_path" in model.received


def test_real_backend_rejects_unknown_media():
    backend = RealTribeBackend(_FakeTribeModel())
    with pytest.raises(ValueError):
        backend.predict_raw(pd.Series({"clip_id": "x", "media_path": "clip.xyz"}))
