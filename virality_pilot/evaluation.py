"""Grouped cross-validation, the headline ΔSpearman bootstrap, and a
within-creator permutation test — the inferential core of the pilot.

Leakage rules enforced here:
* splits are grouped by creator (no creator spans train/test);
* the standardiser is fit inside each training fold (via the pipeline);
* the permutation shuffles labels *within* creator, preserving each creator's
  baseline reach so the test isolates the content signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from .baselines import ADD_BLOCKS, BASE_BLOCKS, MODEL_BLOCKS, make_head
from .feature_store import select_X


def spearman(y: np.ndarray, yhat: np.ndarray) -> float:
    if np.std(yhat) == 0 or np.std(y) == 0:
        return 0.0
    return float(spearmanr(y, yhat).statistic)


def grouped_oof(
    df: pd.DataFrame,
    prefixes: list[str],
    n_splits: int = 5,
) -> np.ndarray:
    """Out-of-fold predictions (aligned to ``df`` row order)."""
    X = select_X(df, prefixes)
    y = df["y"].to_numpy(dtype=np.float64)
    groups = df["creator_id"].to_numpy()
    oof = np.full(len(df), np.nan, dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, groups):
        model = make_head()
        model.fit(X[tr], y[tr])
        oof[te] = model.predict(X[te])
    return oof


def stacked_oof(
    df: pd.DataFrame,
    base_prefixes: list[str],
    add_prefixes: list[str],
    n_splits: int = 5,
) -> np.ndarray:
    """Incremental stacking: base prediction + (add-block on the base residual).

    This measures the *partial* contribution of the add block, giving it its own
    regularisation instead of concatenating heterogeneous blocks under one ridge
    penalty (which lets a large block dilute a strong feature).
    """
    base_oof = grouped_oof(df, base_prefixes, n_splits)
    resid = df.copy()
    resid["y"] = df["y"].to_numpy(dtype=np.float64) - base_oof
    add_oof = grouped_oof(resid, add_prefixes, n_splits)
    return base_oof + add_oof


@dataclass
class PilotResult:
    knobs: dict
    n_clips: int
    n_creators: int
    per_model_spearman: dict[str, float]
    headline_delta: float
    headline_ci: tuple[float, float]
    perm_spearman: float
    perm_pvalue: float
    verdict: list[str] = field(default_factory=list)


def _creator_row_index(df: pd.DataFrame) -> dict[str, np.ndarray]:
    idx: dict[str, np.ndarray] = {}
    creators = df["creator_id"].to_numpy()
    for c in np.unique(creators):
        idx[c] = np.where(creators == c)[0]
    return idx


def bootstrap_delta_spearman(
    df: pd.DataFrame,
    full_oof: np.ndarray,
    base_oof: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """Creator-level bootstrap CI for Spearman(full) - Spearman(base)."""
    y = df["y"].to_numpy(dtype=np.float64)
    by_creator = _creator_row_index(df)
    creators = np.array(list(by_creator.keys()))
    rng = np.random.default_rng(seed)

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(creators, size=len(creators), replace=True)
        rows = np.concatenate([by_creator[c] for c in sampled])
        deltas[b] = spearman(y[rows], full_oof[rows]) - spearman(y[rows], base_oof[rows])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(deltas.mean()), (float(lo), float(hi))


def permutation_test(
    df: pd.DataFrame,
    predict_fn,
    n_perm: int = 200,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Within-creator label permutation for any OOF predictor.

    ``predict_fn(df) -> oof`` maps a (possibly permuted) frame to out-of-fold
    predictions. Shuffling labels *within* each creator preserves the creator
    baseline, so the test isolates the content signal. Returns (observed, p,
    null-dist).
    """
    y = df["y"].to_numpy(dtype=np.float64)
    observed = spearman(y, predict_fn(df))
    by_creator = _creator_row_index(df)
    rng = np.random.default_rng(seed)

    null = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        perm_df = df.copy()
        y_perm = y.copy()
        for rows in by_creator.values():  # shuffle within each creator
            y_perm[rows] = rng.permutation(y_perm[rows])
        perm_df["y"] = y_perm
        null[p] = spearman(y_perm, predict_fn(perm_df))
    p_value = float((1 + np.sum(null >= observed)) / (n_perm + 1))
    return observed, p_value, null


def evaluate(
    df: pd.DataFrame,
    knobs: dict,
    n_splits: int = 5,
    n_boot: int = 1000,
    n_perm: int = 200,
    seed: int = 0,
) -> PilotResult:
    oof = {name: grouped_oof(df, blocks, n_splits) for name, blocks in MODEL_BLOCKS.items()}
    # B3 = baseline stacked with the neural block on the baseline's residual.
    oof["B3"] = stacked_oof(df, BASE_BLOCKS, ADD_BLOCKS, n_splits)
    y = df["y"].to_numpy(dtype=np.float64)
    per_model = {name: spearman(y, o) for name, o in oof.items()}

    delta, ci = bootstrap_delta_spearman(df, oof["B3"], oof["B0+B1"], n_boot, seed)
    perm_obs, perm_p, _ = permutation_test(
        df, lambda d: stacked_oof(d, BASE_BLOCKS, ADD_BLOCKS, n_splits), n_perm, seed
    )

    result = PilotResult(
        knobs=knobs,
        n_clips=len(df),
        n_creators=int(df["creator_id"].nunique()),
        per_model_spearman=per_model,
        headline_delta=delta,
        headline_ci=ci,
        perm_spearman=perm_obs,
        perm_pvalue=perm_p,
    )
    result.verdict = _verdict(result)
    return result


# Region of practical equivalence: |ΔSpearman| below this is treated as "no
# effect" rather than a real gain/loss, so a negligible bootstrap CI that lands
# a hair off zero is not mis-reported as HURT/PASS.
PRACTICAL_MARGIN = 0.02


def _verdict(r: PilotResult) -> list[str]:
    lines: list[str] = []
    lo, hi = r.headline_ci
    eps = PRACTICAL_MARGIN
    beats_chance = r.perm_pvalue < 0.05
    beats_b0 = r.per_model_spearman["B3"] > r.per_model_spearman["B0"]

    lines.append(
        f"B3 beats chance: {'YES' if beats_chance else 'NO'} "
        f"(permutation p = {r.perm_pvalue:.3f})"
    )
    ci_str = f"[{lo:+.3f}, {hi:+.3f}]"
    if lo > eps:
        lines.append(
            "PASS the real bar: neural features add incremental value over "
            f"metadata+embeddings (ΔSpearman 95% CI {ci_str} above the ±{eps} margin)."
        )
    elif hi < -eps:
        lines.append(
            f"Neural features HURT relative to metadata+embeddings (ΔSpearman CI {ci_str} "
            "meaningfully below 0) — check the pipeline."
        )
    else:
        lines.append(
            "Neural features add NO incremental value over their own inputs "
            f"(ΔSpearman ≈ 0, CI {ci_str} within the ±{eps} practical margin) — the "
            "design's null. On real data this would say: use the embeddings directly, "
            "drop the brain step."
        )
    if not beats_b0:
        lines.append("Note: B3 does not beat the metadata-only prior (B0) — content signal is weak.")
    return lines


def format_report(r: PilotResult) -> str:
    w = 64
    out = ["=" * w, "TRIBE STAGE-2 VIRALITY PILOT — RESULTS", "=" * w]
    out.append(
        f"dataset: {r.n_clips} clips / {r.n_creators} creators   backend: {r.knobs.get('backend')}"
    )
    knob_str = ", ".join(
        f"{k}={r.knobs[k]}" for k in ("signal_strength", "b2_unique_signal", "label_noise", "seed")
        if k in r.knobs
    )
    out.append(f"knobs:   {knob_str}")
    out.append("-" * w)
    out.append("Out-of-fold Spearman (grouped by creator):")
    for name in ("B0", "B1", "B2", "B0+B1", "B3"):
        out.append(f"    {name:<7} {r.per_model_spearman[name]:+.3f}")
    out.append("-" * w)
    lo, hi = r.headline_ci
    out.append("HEADLINE — incremental value of the brain step:")
    out.append(f"    ΔSpearman(B3 − B0+B1) = {r.headline_delta:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    out.append(f"    B3 vs chance: Spearman={r.perm_spearman:+.3f}, permutation p={r.perm_pvalue:.3f}")
    out.append("-" * w)
    out.append("VERDICT:")
    for line in r.verdict:
        out.append(f"  • {line}")
    out.append("=" * w)
    return "\n".join(out)
