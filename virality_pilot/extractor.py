"""Stage-1 adapter: turn a clip into a Tribe neural (B2) feature vector.

Two backends behind one interface so the real model is a drop-in:

* ``MockTribeBackend`` (default) — needs **no GPU and no model**.  It renders a
  correctly-shaped ``(T, n_vertices)`` array seeded by ``clip_id`` and injects
  *known* synthetic signal into the a-priori ROIs, so you can validate the whole
  Stage-2 inferential machinery end-to-end on CPU.
* ``RealTribeBackend`` — a documented stub.  Fill in the three marked lines on a
  GPU box (Colab first) and everything downstream is unchanged.

The mock backend intentionally has access to a clip's hidden latent factors
(``_q_shared`` / ``_q_unique``); that is the point of a synthetic validator — we
know ground truth and check the pipeline recovers it.  The real backend has no
such access; it just runs the model.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_FEATURE_MODE,
    Roi,
    feature_names,
    feature_rois,
    n_timesteps_for,
    roi_atlas,
)
from .roi import reduce_to_features

# Amplitude of the latent signal injected into signal-carrying ROIs (mock only).
SIGNAL_AMP: float = 1.5


def _seed(clip_id: str, base_seed: int = 0) -> np.random.Generator:
    h = hashlib.md5(f"{base_seed}:{clip_id}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


class TribeFeatureExtractor(ABC):
    """Interface: clip row -> fixed-length neural feature vector.

    ``full_atlas`` defines the vertex geometry (used to render / read the raw
    brain response); ``feat_atlas`` is the ROI subset actually turned into
    features (a-priori set by default).
    """

    def __init__(self, feature_mode: str = DEFAULT_FEATURE_MODE, base_seed: int = 0):
        self.full_atlas: list[Roi] = roi_atlas()
        self.feat_atlas: list[Roi] = feature_rois(feature_mode, self.full_atlas)
        self.base_seed = base_seed

    def feature_names(self) -> list[str]:
        return feature_names(self.feat_atlas)

    @abstractmethod
    def predict_raw(self, clip: pd.Series) -> np.ndarray:
        """Return the raw ``(n_timesteps, n_vertices)`` brain response."""

    def extract(self, clip: pd.Series) -> np.ndarray:
        """Full Stage-2A: raw brain response -> ROI feature vector."""
        raw = self.predict_raw(clip)
        return reduce_to_features(raw, self.feat_atlas)


class MockTribeBackend(TribeFeatureExtractor):
    """Synthetic, deterministic, CPU-only stand-in for Tribe V2."""

    def predict_raw(self, clip: pd.Series) -> np.ndarray:
        rng = _seed(str(clip["clip_id"]), self.base_seed)
        t = n_timesteps_for(float(clip["length_s"]))
        n_v = self.full_atlas[-1].stop
        raw = rng.standard_normal((t, n_v)).astype(np.float64)

        q_shared = float(clip.get("_q_shared", 0.0))
        q_unique = float(clip.get("_q_unique", 0.0))
        # Inject known signal as a per-ROI mean shift.  Averaging ~hundreds of
        # vertices cancels the noise, so the ROI-mean feature recovers it.
        for roi in self.full_atlas:
            if roi.role == "value":
                raw[:, roi.start : roi.stop] += SIGNAL_AMP * q_shared
            elif roi.role == "self":
                raw[:, roi.start : roi.stop] += SIGNAL_AMP * q_unique
            # sensory / other ROIs are negative controls: no signal.
        return raw


class RealTribeBackend(TribeFeatureExtractor):
    """Adapter to the actual Tribe V2 model. Run on a GPU (Colab first).

    Implement the three marked steps and this class becomes a drop-in for
    ``MockTribeBackend`` with no other change to the harness.  Sketch::

        from tribev2 import TribeModel
        from tribev2.utils import summarize_by_roi

        class RealTribeBackend(TribeFeatureExtractor):
            def __init__(self, model, **kw):
                super().__init__(**kw)
                self._model = model            # TribeModel.from_pretrained(...)

            def predict_raw(self, clip):
                # 1. build events for the clip's media file
                events = self._model.get_events_dataframe(video_path=clip["path"])
                # 2. run inference -> (n_kept_segments, n_vertices)
                preds, _segments = self._model.predict(events)
                return preds

    To match the a-priori ROI set exactly, override ``extract`` to route
    ``preds`` through ``summarize_by_roi`` (cortex) / the subcortical mask
    instead of the mock atlas, then apply the same temporal stats.
    """

    def predict_raw(self, clip: pd.Series) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError(
            "RealTribeBackend is a stub. Implement predict_raw() on a GPU box "
            "using TribeModel.from_pretrained(...).predict(...). See the class "
            "docstring. The mock backend runs everything else on CPU."
        )


def get_extractor(backend: str = "mock", **kwargs) -> TribeFeatureExtractor:
    backend = backend.lower()
    if backend == "mock":
        return MockTribeBackend(**kwargs)
    if backend == "real":
        return RealTribeBackend(**kwargs)
    raise ValueError(f"unknown backend {backend!r} (use 'mock' or 'real')")
