"""Atomic NumPy writers that always write to the exact requested path."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def _temp_path(path: Path, suffix: str) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp{suffix}")


def save_npz(path: Path, *, compressed: bool = False, **arrays: np.ndarray) -> None:
    """Write an ``.npz`` archive to ``path`` without NumPy appending a suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path, ".npz")
    try:
        saver = np.savez_compressed if compressed else np.savez
        saver(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_npy(path: Path, array: np.ndarray) -> None:
    """Write an ``.npy`` array to ``path`` without NumPy appending a suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path, ".npy")
    try:
        with tmp.open("wb") as handle:
            np.save(handle, array)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
