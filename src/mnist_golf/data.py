"""Official MNIST IDX loading with checksum-verified downloads."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import struct
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .paths import default_data_dir, repo_root as repo_root

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DOWNLOAD_TIMEOUT_SECONDS = 60.0

MNIST_FILES: dict[str, dict[str, str | int]] = {
    "train-images-idx3-ubyte.gz": {
        "sha256": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        "size": 9_912_422,
    },
    "train-labels-idx1-ubyte.gz": {
        "sha256": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        "size": 28_881,
    },
    "t10k-images-idx3-ubyte.gz": {
        "sha256": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "size": 1_648_877,
    },
    "t10k-labels-idx1-ubyte.gz": {
        "sha256": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        "size": 4_542,
    },
}

SPLIT_FILES: dict[str, tuple[str, str]] = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}


def _split_filenames(splits: Iterable[str]) -> list[str]:
    filenames: list[str] = []
    for split in splits:
        if split not in SPLIT_FILES:
            raise ValueError(f"Unknown MNIST split: {split!r}")
        for filename in SPLIT_FILES[split]:
            if filename not in filenames:
                filenames.append(filename)
    return filenames


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str) -> None:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )


def _download_file(url: str, target: Path, expected_sha256: str) -> None:
    """Download to a sibling temp file, verify it, then atomically replace."""
    temp = target.with_name(f".{target.name}.{os.getpid()}.part")
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            with temp.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        verify_file(temp, expected_sha256)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def download_mnist(
    data_dir: str | Path | None = None,
    *,
    splits: tuple[str, ...] = ("train", "test"),
) -> Path:
    """Download missing or invalid official IDX files for the requested splits."""
    target = Path(data_dir) if data_dir is not None else default_data_dir()
    target.mkdir(parents=True, exist_ok=True)
    for filename in _split_filenames(splits):
        expected_sha256 = str(MNIST_FILES[filename]["sha256"])
        path = target / filename
        if path.exists():
            try:
                verify_file(path, expected_sha256)
                continue
            except ValueError:
                print(f"{path} failed SHA-256 verification; re-downloading")
        url = BASE_URL + filename
        print(f"Downloading {url}")
        _download_file(url, path, expected_sha256)
    return target


def _read_gzip(path: Path) -> bytes:
    with gzip.open(path, "rb") as handle:
        return handle.read()


def load_idx_images(path: str | Path) -> np.ndarray:
    raw = _read_gzip(Path(path))
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051 or len(raw) != 16 + count * rows * cols:
        raise ValueError(f"Invalid IDX image file: {path}")
    return (
        np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols).copy()
    )


def load_idx_labels(path: str | Path) -> np.ndarray:
    raw = _read_gzip(Path(path))
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049 or len(raw) != 8 + count:
        raise ValueError(f"Invalid IDX label file: {path}")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).copy()


def _load_split(
    root: Path, split: str, *, download: bool
) -> tuple[np.ndarray, np.ndarray]:
    files = _split_filenames((split,))
    if download:
        download_mnist(root, splits=(split,))
    for filename in files:
        verify_file(root / filename, str(MNIST_FILES[filename]["sha256"]))
    return load_idx_images(root / files[0]), load_idx_labels(root / files[1])


def load_mnist(
    data_dir: str | Path | None = None,
    *,
    download: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official 60,000/10,000 MNIST train/test splits as uint8 arrays."""
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    x_train, y_train = _load_split(root, "train", download=download)
    x_test, y_test = _load_split(root, "test", download=download)
    return x_train, y_train, x_test, y_test


def load_train_mnist(
    data_dir: str | Path | None = None,
    *,
    download: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load only the training split; test IDX files are never opened."""
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    return _load_split(root, "train", download=download)


if __name__ == "__main__":
    root = download_mnist()
    xtr, ytr, xte, yte = load_mnist(root)
    print(f"train: {xtr.shape} labels {ytr.shape}")
    print(f"test:  {xte.shape} labels {yte.shape}")
    print("all SHA-256 checks passed")
