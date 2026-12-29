"""Convenience alias for :mod:`atb.p8_real_vector_gate` (P8 vector gate).

Re-exports the CLI entry point and core gate functions; no extra dependency.
"""

from __future__ import annotations

from .p8_real_vector_gate import (  # noqa: F401
    main,
    parse_args,
    build_fixture_dataset,
    write_gate,
)
from .real_vector_gate import (  # noqa: F401
    evaluate_gate,
    summarize,
    DEFAULT_CONFIG,
    THRESHOLD_NOTE,
)
