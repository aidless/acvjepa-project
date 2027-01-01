"""Convenience alias for :mod:`atb.p5_neural_jepa` (P5 minimal NumPy JEPA).

Importing this module does not add any third-party dependency; it re-exports the
public functions of the P5 module for callers that prefer the shorter name.
"""

from __future__ import annotations

from .p5_neural_jepa import (  # noqa: F401
    make_jepa_data,
    split_random,
    split_heldout_action,
    encode_actions,
    run_variant,
    run_p5,
    main,
    VARIANTS,
    METRIC_KEYS,
    TOY_DISCLAIMER,
)
