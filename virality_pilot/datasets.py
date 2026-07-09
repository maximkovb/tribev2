"""Synthetic content dataset with a *controlled* signal structure.

The generator exists so you can validate the Stage-2 statistics before spending
anything on GPU inference or data collection.  Its generative model mirrors the
experiment design's crux:

* every clip has a latent quality split into ``_q_shared`` and ``_q_unique``;
* the label (log engagement rate) depends on both, weighted by
  ``signal_strength`` and by ``b2_unique_signal`` (u);
* ``_q_shared`` also leaks into the raw-embedding block (B1), but ``_q_unique``
  does **not** — it lives only in the neural block (B2).

Consequences the harness should recover:

* ``signal_strength = 0``      -> nothing beats the metadata prior (B0).
* ``u = 0``                    -> B2 is redundant with B1 (incremental Δ ≈ 0).
* ``signal_strength, u > 0``   -> B3 beats (B0+B1): the neural step adds signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_TOPICS = 7

# Public columns the "real" pipeline would also have; latent columns are prefixed
# with "_" and would NOT exist in real data (they are ground truth for the mock).
LATENT_COLUMNS = ["_q_shared", "_q_unique", "_creator_baseline"]


def generate_synthetic_dataset(
    n_creators: int = 20,
    clips_per_creator: int = 15,
    signal_strength: float = 0.7,
    b2_unique_signal: float = 0.5,
    label_noise: float = 0.7,
    seed: int = 0,
) -> pd.DataFrame:
    """Return a DataFrame of clips with metadata, hidden latents, and label ``y``.

    Parameters
    ----------
    signal_strength :
        Weight of the content-quality signal in the label (0 = label is pure
        distribution + noise).
    b2_unique_signal : float in [0, 1]
        Fraction of the quality signal that is unique to the neural block (B2)
        and absent from embeddings (B1).  This is the knob that determines
        whether the brain step *can* add incremental value.
    label_noise :
        Std of irreducible label noise.
    """
    if not 0.0 <= b2_unique_signal <= 1.0:
        raise ValueError("b2_unique_signal must be in [0, 1]")
    rng = np.random.default_rng(seed)
    u = float(b2_unique_signal)

    rows = []
    for ci in range(n_creators):
        creator_id = f"creator_{ci:03d}"
        creator_baseline = rng.standard_normal()  # reach / audience-size effect
        followers = float(np.exp(9.0 + 1.2 * creator_baseline + 0.1 * rng.standard_normal()))
        for j in range(clips_per_creator):
            clip_id = f"{creator_id}__c{j:03d}"
            q_shared = rng.standard_normal()
            q_unique = rng.standard_normal()
            length_s = float(rng.uniform(15.0, 120.0))
            post_hour = int(rng.integers(0, 24))
            topic_id = int(rng.integers(0, N_TOPICS))

            # length has a mild, real effect so B0 has a second handle beyond reach
            length_effect = 0.15 * ((length_s - 67.5) / 30.0)
            quality = np.sqrt(1.0 - u) * q_shared + np.sqrt(u) * q_unique
            y = (
                creator_baseline
                + length_effect
                + signal_strength * quality
                + label_noise * rng.standard_normal()
            )

            rows.append(
                {
                    "clip_id": clip_id,
                    "creator_id": creator_id,
                    "followers": followers,
                    "length_s": length_s,
                    "post_hour": post_hour,
                    "topic_id": topic_id,
                    "y": float(y),
                    "_q_shared": float(q_shared),
                    "_q_unique": float(q_unique),
                    "_creator_baseline": float(creator_baseline),
                }
            )

    return pd.DataFrame(rows)
