"""Unit tests for the CPU pieces: extractor, ROI reduction, features, store."""

import numpy as np
import pandas as pd
import pytest

from virality_pilot.config import (
    FSAVERAGE5_N_VERTICES,
    feature_names,
    n_timesteps_for,
    roi_atlas,
)
from virality_pilot.datasets import generate_synthetic_dataset
from virality_pilot.extractor import MockTribeBackend, get_extractor
from virality_pilot.feature_store import (
    block_columns,
    build_feature_store,
    read_feature_store,
    select_X,
    write_feature_store,
)
from virality_pilot.features import build_b0, build_b1
from virality_pilot.roi import reduce_to_features


def _clip(clip_id="creator_000__c000", length_s=60.0, q_shared=0.0, q_unique=0.0):
    return pd.Series(
        {"clip_id": clip_id, "length_s": length_s, "_q_shared": q_shared, "_q_unique": q_unique}
    )


def test_atlas_covers_all_vertices_contiguously():
    atlas = roi_atlas()
    assert atlas[0].start == 0
    assert atlas[-1].stop == FSAVERAGE5_N_VERTICES
    for a, b in zip(atlas, atlas[1:]):
        assert a.stop == b.start  # no gaps / overlaps


def test_mock_predict_raw_shape():
    be = MockTribeBackend()
    raw = be.predict_raw(_clip(length_s=45.0))
    assert raw.ndim == 2
    assert raw.shape[0] == n_timesteps_for(45.0)
    assert raw.shape[1] == FSAVERAGE5_N_VERTICES


def test_extract_length_matches_feature_names():
    be = MockTribeBackend()
    vec = be.extract(_clip())
    assert vec.shape == (len(feature_names()),)
    assert len(be.feature_names()) == len(feature_names())


def test_extract_is_deterministic():
    be = MockTribeBackend()
    v1 = be.extract(_clip(clip_id="x", q_shared=0.5))
    v2 = be.extract(_clip(clip_id="x", q_shared=0.5))
    np.testing.assert_allclose(v1, v2)


def test_signal_injected_into_value_rois():
    """Higher _q_shared -> higher mean activation in value ROIs (VMPFC)."""
    be = MockTribeBackend()
    names = be.feature_names()
    vmpfc_mean = names.index("VMPFC__mean")
    v1_mean = names.index("V1__mean")

    low = be.extract(_clip(clip_id="a", q_shared=-2.0))
    high = be.extract(_clip(clip_id="a", q_shared=2.0))
    # value ROI tracks the shared quality latent
    assert high[vmpfc_mean] > low[vmpfc_mean] + 1.0
    # sensory control ROI does not
    assert abs(high[v1_mean] - low[v1_mean]) < 0.5


def test_reduce_to_features_ordering():
    atlas = roi_atlas()
    raw = np.zeros((10, FSAVERAGE5_N_VERTICES))
    vec = reduce_to_features(raw, atlas)
    assert vec.shape == (len(feature_names(atlas)),)
    np.testing.assert_allclose(vec, 0.0)  # flat input -> all stats zero


def test_get_extractor_real_requires_model():
    # RealTribeBackend now runs the actual model, so it requires one.
    with pytest.raises(TypeError):
        get_extractor("real")


def test_build_b0_b1_shapes():
    clips = generate_synthetic_dataset(n_creators=4, clips_per_creator=5, seed=3)
    b0, b0_names = build_b0(clips)
    b1, b1_names = build_b1(clips, dim=16, seed=3)
    assert b0.shape == (len(clips), len(b0_names))
    assert b1.shape == (len(clips), 16) == (len(clips), len(b1_names))


def test_feature_store_roundtrip(tmp_path):
    clips = generate_synthetic_dataset(n_creators=4, clips_per_creator=5, seed=3)
    store = build_feature_store(clips, MockTribeBackend(base_seed=3), b1_dim=16, seed=3)
    path = write_feature_store(store, tmp_path / "fs.parquet")
    back = read_feature_store(path)

    pd.testing.assert_frame_equal(store, back)
    assert set(block_columns(back, ["b0"])) | set(block_columns(back, ["b1"])) | set(
        block_columns(back, ["b2"])
    ) == set(c for c in back.columns if c not in ("creator_id", "y"))
    assert select_X(back, ["b2"]).shape == (len(clips), len(feature_names()))
