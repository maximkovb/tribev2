"""Stage-2 virality-prediction pilot harness for Tribe V2.

A CPU-only, mock-first scaffold that validates the experiment design's
inferential machinery end-to-end before any GPU inference or data collection.
See ``docs/tribe_stage2_experiment_design.md`` for the full protocol and
``virality_pilot/README.md`` for how to swap in the real Tribe backend.
"""

from __future__ import annotations

from .evaluation import PilotResult, evaluate, format_report
from .extractor import MockTribeBackend, RealTribeBackend, get_extractor

# Note: import ``run`` from ``virality_pilot.run_pilot`` directly (keeping it out
# of the package __init__ avoids a double-import warning under ``python -m``).

__all__ = [
    "evaluate",
    "format_report",
    "PilotResult",
    "get_extractor",
    "MockTribeBackend",
    "RealTribeBackend",
]
