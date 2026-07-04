"""Constants and the (mock) ROI atlas for the Stage-2 virality pilot.

The numbers here mirror the real Tribe V2 output surface so that the
`mock` and `real` extractor backends are shape-compatible drop-ins:

* Tribe's released checkpoint predicts the ``fsaverage5`` cortical surface,
  which has 10,242 vertices per hemisphere -> 20,484 total.
* A repetition time (TR) of ~1.49 s is used to turn a clip's duration into a
  number of predicted time steps.

The "atlas" below is a deliberately simple contiguous partition of the vertex
axis into named regions.  In the *real* pipeline you would replace it with the
repo's HCP-MMP parcellation via ``tribev2.utils.summarize_by_roi`` (cortex) and
the Harvard-Oxford subcortical mask; the a-priori ROI *names and roles* stay the
same so the downstream harness does not change.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---- Tribe output geometry -------------------------------------------------

FSAVERAGE5_N_VERTICES: int = 20_484  # 10,242 per hemisphere * 2
DEFAULT_TR: float = 1.49  # seconds; Algonauts2025 sampling interval
MIN_TIMESTEPS: int = 8
MAX_TIMESTEPS: int = 80


def n_timesteps_for(length_s: float, tr: float = DEFAULT_TR) -> int:
    """Number of predicted TRs for a clip of ``length_s`` seconds."""
    return int(min(MAX_TIMESTEPS, max(MIN_TIMESTEPS, round(length_s / tr))))


# ---- ROI atlas -------------------------------------------------------------

# Role controls (a) whether an ROI is part of the pre-registered a-priori set
# and (b) whether the *mock* backend injects synthetic signal into it.
#   value   -> carries the "shared" quality signal (also present in embeddings)
#   self    -> carries the "unique" quality signal (NOT present in embeddings)
#   sensory -> negative control: never carries signal
APRIORI_ROIS: list[tuple[str, str]] = [
    ("VMPFC", "value"),
    ("mPFC", "value"),
    ("precuneus", "self"),
    ("TPJ", "self"),
    ("angular_gyrus", "self"),
    ("V1", "sensory"),
    ("A1", "sensory"),
]

N_FILLER_ROIS: int = 43  # -> 50 ROIs total, roughly HCP-network granularity

TEMPORAL_STATS: list[str] = ["mean", "std", "range", "slope"]


@dataclass(frozen=True)
class Roi:
    name: str
    role: str  # value | self | sensory | other
    start: int  # first vertex index (inclusive)
    stop: int  # last vertex index (exclusive)

    @property
    def apriori(self) -> bool:
        return self.role in {"value", "self", "sensory"}


def roi_atlas(n_vertices: int = FSAVERAGE5_N_VERTICES) -> list[Roi]:
    """Return the ordered list of ROIs as contiguous vertex blocks."""
    names_roles = list(APRIORI_ROIS) + [
        (f"ROI_{i:02d}", "other") for i in range(len(APRIORI_ROIS), len(APRIORI_ROIS) + N_FILLER_ROIS)
    ]
    n = len(names_roles)
    edges = [round(i * n_vertices / n) for i in range(n + 1)]
    return [
        Roi(name=name, role=role, start=edges[i], stop=edges[i + 1])
        for i, (name, role) in enumerate(names_roles)
    ]


DEFAULT_FEATURE_MODE = "apriori"


def feature_rois(mode: str = DEFAULT_FEATURE_MODE, atlas: list[Roi] | None = None) -> list[Roi]:
    """ROIs used to build the B2 feature vector.

    ``apriori`` (default) = the small pre-registered set (the design doc's
    *primary* analysis); ``all`` = every ROI (the *exploratory*, FDR-corrected
    analysis).  Restricting to the a-priori set keeps B2 low-dimensional, which
    is both theory-driven and much better behaved statistically.
    """
    atlas = atlas or roi_atlas()
    if mode == "all":
        return list(atlas)
    if mode == "apriori":
        return [r for r in atlas if r.apriori]
    raise ValueError(f"unknown feature mode {mode!r} (use 'apriori' or 'all')")


def feature_names(atlas: list[Roi] | None = None) -> list[str]:
    """Flat B2 feature names: ``<roi>__<stat>`` in atlas order."""
    atlas = atlas if atlas is not None else feature_rois()
    return [f"{roi.name}__{stat}" for roi in atlas for stat in TEMPORAL_STATS]


def rois_by_role(role: str, atlas: list[Roi] | None = None) -> list[Roi]:
    atlas = atlas or roi_atlas()
    return [r for r in atlas if r.role == role]
