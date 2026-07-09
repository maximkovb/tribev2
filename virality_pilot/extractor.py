"""Stage-1 adapter: turn a clip into a Tribe neural (B2) feature vector.

Two backends behind one interface so the real model is a drop-in:

* ``MockTribeBackend`` (default) — needs **no GPU and no model**.  It renders a
  correctly-shaped ``(T, n_vertices)`` array seeded by ``clip_id`` and injects
  *known* synthetic signal into the a-priori ROIs, so you can validate the whole
  Stage-2 inferential machinery end-to-end on CPU.
* ``RealTribeBackend`` — runs the actual model via the documented public API
  (``get_events_dataframe`` -> ``predict``).  Needs a GPU (run it in Colab); the
  harness downstream is unchanged.

The mock backend intentionally has access to a clip's hidden latent factors
(``_q_shared`` / ``_q_unique``); that is the point of a synthetic validator — we
know ground truth and check the pipeline recovers it.  The real backend has no
such access; it just runs the model.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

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
        self.feature_mode = feature_mode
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


# Map a media file extension to the get_events_dataframe keyword it belongs to.
_SUFFIX_KWARG = {
    **{s: "video_path" for s in (".mp4", ".avi", ".mkv", ".mov", ".webm")},
    **{s: "audio_path" for s in (".wav", ".mp3", ".flac", ".ogg")},
    **{s: "text_path" for s in (".txt",)},
}


class RealTribeBackend(TribeFeatureExtractor):
    """Adapter to the actual Tribe V2 model (GPU required; run in Colab).

    Drop-in for :class:`MockTribeBackend` — same ``extract(clip) -> vector``
    interface — but the vector now comes from real simulated brain activity.

    Parameters
    ----------
    model :
        A loaded ``TribeModel`` (``TribeModel.from_pretrained("facebook/tribev2")``).
    media_column :
        Column of the clip row holding the path/URL to the media file.

    Notes
    -----
    ``extract`` reduces the model's cortical output with a *positional* atlas so
    the pipeline runs end-to-end immediately.  For anatomically-labelled a-priori
    ROIs (VMPFC, precuneus, …) reduce ``preds`` with
    ``tribev2.utils.summarize_by_roi`` and select the a-priori HCP labels instead
    — see ``stage1_extract.py``.  The public ``get_events_dataframe`` / ``predict``
    calls below are the stable, documented API; validate once on a GPU.
    """

    def __init__(self, model, media_column: str = "media_path",
                 feature_mode: str = DEFAULT_FEATURE_MODE, base_seed: int = 0):
        super().__init__(feature_mode, base_seed)
        self._model = model
        self.media_column = media_column

    def predict_raw(self, clip: pd.Series) -> np.ndarray:  # pragma: no cover - needs GPU
        media = str(clip[self.media_column])
        suffix = Path(media).suffix.lower()
        if suffix not in _SUFFIX_KWARG:
            raise ValueError(f"unsupported media type {suffix!r} for {media!r}")
        events = self._model.get_events_dataframe(**{_SUFFIX_KWARG[suffix]: media})
        preds, _segments = self._model.predict(events)
        return np.asarray(preds, dtype=np.float64)

    def extract(self, clip: pd.Series) -> np.ndarray:  # pragma: no cover - needs GPU
        preds = self.predict_raw(clip)  # (n_timesteps, n_vertices)
        atlas = roi_atlas(n_vertices=preds.shape[1])
        feat = feature_rois(self.feature_mode, atlas)
        return reduce_to_features(preds, feat)


def get_extractor(backend: str = "mock", **kwargs) -> TribeFeatureExtractor:
    backend = backend.lower()
    if backend == "mock":
        return MockTribeBackend(**kwargs)
    if backend == "real":
        return RealTribeBackend(**kwargs)
    raise ValueError(f"unknown backend {backend!r} (use 'mock' or 'real')")
