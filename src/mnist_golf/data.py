"""Official MNIST IDX loading with checksum-verified downloads."""

from __future__ import annotations

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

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


def repo_root() -> Path:
    """Return the directory containing pyproject.toml."""
    return Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    return repo_root() / "local" / "data" / "raw"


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


def download_mnist(data_dir: str | Path | None = None) -> Path:
    """Download missing official IDX files and verify every file's SHA-256."""
    target = Path(data_dir) if data_dir is not None else default_data_dir()
    target.mkdir(parents=True, exist_ok=True)
    for filename, meta in MNIST_FILES.items():
        path = target / filename
        if not path.exists():
            url = BASE_URL + filename
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)
        verify_file(path, str(meta["sha256"]))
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


def load_mnist(
    data_dir: str | Path | None = None,
    *,
    download: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official 60,000/10,000 MNIST train/test splits as uint8 arrays."""
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    if download:
        download_mnist(root)
    for filename, meta in MNIST_FILES.items():
        verify_file(root / filename, str(meta["sha256"]))
    x_train = load_idx_images(root / "train-images-idx3-ubyte.gz")
    y_train = load_idx_labels(root / "train-labels-idx1-ubyte.gz")
    x_test = load_idx_images(root / "t10k-images-idx3-ubyte.gz")
    y_test = load_idx_labels(root / "t10k-labels-idx1-ubyte.gz")
    return x_train, y_train, x_test, y_test


if __name__ == "__main__":
    root = download_mnist()
    xtr, ytr, xte, yte = load_mnist(root)
    print(f"train: {xtr.shape} labels {ytr.shape}")
    print(f"test:  {xte.shape} labels {yte.shape}")
    print("all SHA-256 checks passed")
