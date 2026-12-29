"""Convenience alias for :mod:`atb.p6_sigreg` (P6 SIGReg experiment)."""

from __future__ import annotations

from .p6_sigreg import (  # noqa: F401
    sigreg_loss_and_grad,
    empirical_ecf,
    random_projection_matrix,
    run_p6,
    run_variant,
    main,
    VARIANTS,
    METRIC_KEYS,
    TOY_DISCLAIMER,
    T_GRID,
    TARGET_ECF,
)
