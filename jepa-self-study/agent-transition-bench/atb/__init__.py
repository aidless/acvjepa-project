"""agent-transition-bench (atb): offline P0-P9 evaluation toolkit.

Adapted (rewritten, NumPy-only) from:
  - jepa_memory_baseline_audit.py   (P0: baseline audit, split, bootstrap, Ridge, kNN)
  - jepa_action_conditioning_experiment.py (P1: action-conditioned vs state-only)

This package does NOT train a real JEPA world model, does NOT connect to any
Agent, and does NOT download data. All demo data are synthetic. See README.md
for the P0-P9 gate conditions and explicit blockers.

Only NumPy + Python standard library are allowed.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Future-field patterns that must never appear in source features (leak scan).
LEAKAGE_PATTERNS: tuple[str, ...] = (
    "state_after",
    "tool_result",
    "result_",
    "next_",
    "future_",
    "target_",
    "label_",
)
