"""Build the training NPZ used by the independent discrete search."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features import load_or_build_features
from ..paths import resolve_cli_path


def write_training_npz(path: str | Path) -> Path:
    """Write only the 60,000 training split; test data stays out of training."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    f_train, y_train, _, _ = load_or_build_features(variant="154")
    np.savez(target, x=f_train, y=y_train.astype(np.int64))
    print(f"wrote {target}: x={f_train.shape}, y={y_train.shape}")
    return target


if __name__ == "__main__":
    write_training_npz(resolve_cli_path(None, "local", "cache", "train.npz"))
