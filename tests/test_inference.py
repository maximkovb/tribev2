"""Validate the inferential machinery: it should detect incremental signal when
present, report a null when the neural block is redundant or there is no signal,
and the incremental ΔSpearman should rise with the 'unique signal' knob."""

import numpy as np

from virality_pilot.run_pilot import run

# small/fast settings for CI
FAST = dict(n_creators=10, clips_per_creator=8, n_splits=4, n_boot=200, n_perm=40)


def test_signal_present_beats_baseline():
    """Strong unique neural signal -> B3 clears the 'real bar' (ΔSpearman CI > 0)."""
    r = run(signal_strength=1.0, b2_unique_signal=0.6, label_noise=0.4, seed=1, **FAST)
    assert r.per_model_spearman["B3"] > r.per_model_spearman["B0+B1"]
    assert r.headline_ci[0] > 0.0  # lower CI bound excludes zero
    assert r.perm_pvalue < 0.05


def test_pure_null_reports_no_signal():
    """No content signal -> the neural block adds no positive incremental value."""
    r = run(signal_strength=0.0, b2_unique_signal=0.5, label_noise=1.0, seed=2, **FAST)
    assert r.headline_ci[0] < 0.02  # lower CI does not clear the positive margin
    assert r.headline_delta < 0.05  # no meaningful incremental gain


def test_incremental_value_increases_with_unique_signal():
    """The knob does what it claims: more unique signal -> larger ΔSpearman."""
    common = dict(signal_strength=1.0, label_noise=0.4, seed=5, **FAST)
    low = run(b2_unique_signal=0.0, **common)
    high = run(b2_unique_signal=0.8, **common)
    assert high.headline_delta > low.headline_delta


def test_end_to_end_smoke_with_parquet(tmp_path):
    """Full pipeline runs, round-trips through parquet, and reports every model."""
    r = run(seed=0, store_path=tmp_path / "store.parquet", n_boot=100, n_perm=20,
            n_creators=8, clips_per_creator=6, n_splits=4)
    assert (tmp_path / "store.parquet").exists()
    for name in ("B0", "B1", "B2", "B0+B1", "B3"):
        assert name in r.per_model_spearman
        assert np.isfinite(r.per_model_spearman[name])
    assert isinstance(r.verdict, list) and r.verdict
    assert r.n_clips == 48
