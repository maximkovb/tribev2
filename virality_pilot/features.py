"""Build the B0 (metadata) and B1 (raw-embedding) feature blocks.

B2 (neural) is produced by the extractor, not here.  B1 is a synthetic stand-in
for mean-pooled Tribe *input* embeddings (Llama / DINOv2 / V-JEPA / Wav2Vec):
it deliberately carries the shared quality latent ``_q_shared`` but never the
unique latent ``_q_unique`` — that separation is what makes the "does the brain
beat its own inputs?" test meaningful.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .datasets import N_TOPICS


def _rng(clip_id: str, seed: int) -> np.random.Generator:
    h = hashlib.md5(f"{seed}:b1:{clip_id}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def build_b0(clips: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Metadata features: reach, length, posting time (cyclic), topic (one-hot)."""
    log_followers = np.log(clips["followers"].to_numpy(dtype=np.float64))
    length = clips["length_s"].to_numpy(dtype=np.float64)
    hour = clips["post_hour"].to_numpy(dtype=np.float64)
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)
    topic = clips["topic_id"].to_numpy(dtype=int)
    topic_oh = np.zeros((len(clips), N_TOPICS), dtype=np.float64)
    topic_oh[np.arange(len(clips)), topic] = 1.0

    X = np.column_stack([log_followers, length, hour_sin, hour_cos, topic_oh])
    names = ["log_followers", "length_s", "post_hour_sin", "post_hour_cos"]
    names += [f"topic_{i}" for i in range(N_TOPICS)]
    return X, names


def build_b1(
    clips: pd.DataFrame,
    dim: int = 32,
    latent_k: int = 8,
    noise: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Synthetic raw-embedding block. ``_q_shared`` is one linear direction."""
    # Shared random projection W (fixed across clips), so q_shared is recoverable.
    w_rng = np.random.default_rng(seed)
    W = w_rng.standard_normal((dim, latent_k))

    X = np.empty((len(clips), dim), dtype=np.float64)
    q_shared = clips["_q_shared"].to_numpy(dtype=np.float64)
    for i, (_, clip) in enumerate(clips.iterrows()):
        rng = _rng(str(clip["clip_id"]), seed)
        latent = rng.standard_normal(latent_k)
        latent[0] = q_shared[i]  # first coordinate = shared quality latent
        X[i] = W @ latent + noise * rng.standard_normal(dim)
    names = [f"emb_{i:02d}" for i in range(dim)]
    return X, names
