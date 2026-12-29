"""Build the training NPZ used by the independent discrete search."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features import load_or_build_train_features
from ..paths import default_train_npz_path
from ..storage import save_npz


def write_training_npz(path: str | Path) -> Path:
    """Write only the 60,000 training split; test data stays out of training."""
    target = Path(path)
    f_train, y_train = load_or_build_train_features(variant="154")
    save_npz(target, x=f_train, y=y_train.astype(np.int64))
    print(f"wrote {target}: x={f_train.shape}, y={y_train.shape}")
    return target


def main() -> Path:
    return write_training_npz(default_train_npz_path())


if __name__ == "__main__":
    main()
