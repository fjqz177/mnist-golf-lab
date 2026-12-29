"""Default BLAS/OpenMP thread limits, applied before NumPy is imported.

Import this module before importing NumPy or SciPy in training entry points.
Explicitly configured environment variables are respected.
"""

from __future__ import annotations

import os

_THREAD_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def configure_single_thread_defaults() -> None:
    for name in _THREAD_ENV_VARS:
        os.environ.setdefault(name, "1")


configure_single_thread_defaults()
