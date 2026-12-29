"""The 57 hand-crafted features used by the 154- and 147-byte classifiers.

The array shape produced by ``np.fft.irfftn`` is a common source of confusion:
with no ``s=`` argument, the final axis is treated as a half-spectrum of length
28, so the real inverse transform has length ``2 * (28 - 1) = 54``.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from .data import load_mnist, load_train_mnist
from .paths import (
    default_data_dir,
    default_feature_cache_path,
    default_train_feature_cache_path,
)
from .storage import save_npz

# Bump when feature formulas or the cache format change.
FEATURE_CACHE_VERSION = 2
VARIANT_WIDTHS = {"154": 57, "147": 54}


def validate_image(image: np.ndarray) -> np.ndarray:
    """Return a 28x28 uint8 image (0-255); reject normalized or wrong-shape input."""
    array = np.asarray(image)
    if array.shape != (28, 28):
        raise ValueError(f"Expected a 28x28 image, got {array.shape}")
    if array.dtype != np.uint8:
        raise TypeError(
            f"Expected uint8 image data in 0..255 (no normalization), got {array.dtype}"
        )
    return array


def validate_image_batch(images: np.ndarray) -> np.ndarray:
    """Return an (N, 28, 28) uint8 batch; reject normalized or wrong-shape input."""
    array = np.asarray(images)
    if array.ndim != 3 or array.shape[1:] != (28, 28):
        raise ValueError(f"Expected shape (N, 28, 28), got {array.shape}")
    if array.dtype != np.uint8:
        raise TypeError(
            f"Expected uint8 image data in 0..255 (no normalization), got {array.dtype}"
        )
    return array


def derivatives(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``np.gradient(X)`` and ``np.gradient(np.gradient(X))``.

    For a 28x28 image the shapes are ``(2, 28, 28)`` and ``(3, 2, 28, 28)``.
    """
    first = np.asarray(np.gradient(image))
    second = np.asarray(np.gradient(first))
    return first, second


def product_map(image: np.ndarray) -> np.ndarray:
    """Compute ``X * d(d(X))``, shape ``(3, 2, 28, 28)``."""
    _, second = derivatives(image)
    return image * second


def transformed_map(image: np.ndarray) -> np.ndarray:
    """Compute ``irfftn(X * d(d(X)))``, shape ``(3, 2, 28, 54)``."""
    return np.fft.irfftn(product_map(image))


def extract_features_one(image: np.ndarray, variant: str = "154") -> np.ndarray:
    """Return the exact feature vector used by the published program.

    variant="154": ``.T[:, :3].flat[:57]`` (57 features).
    variant="147": ``.T[:3, :3].flat`` (3 x 3 x 2 x 3 = 54 features).
    """
    image = validate_image(image)
    transformed_t = np.fft.irfftn(image * np.gradient(np.gradient(image))).T
    if variant == "154":
        return np.asarray(transformed_t[:, :3].flat[:57])
    if variant == "147":
        return np.asarray(transformed_t[:3, :3].flat)
    raise ValueError(f"Unknown feature variant: {variant}")


def extract_features_batch(images: np.ndarray, variant: str = "154") -> np.ndarray:
    """Apply :func:`extract_features_one` independently to every image."""
    images = validate_image_batch(images)
    width = VARIANT_WIDTHS.get(variant)
    if width is None:
        raise ValueError(f"Unknown feature variant: {variant}")
    out = np.empty((len(images), width), dtype=np.float64)
    for index, image in enumerate(images):
        out[index] = extract_features_one(image, variant)
    return out


def _data_key(data_dir: str | Path | None) -> str:
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    return str(root.resolve())


def _cache_suffix(data_dir: str | Path | None) -> str:
    if data_dir is None:
        return ""
    digest = hashlib.sha256(_data_key(data_dir).encode("utf-8")).hexdigest()[:10]
    return f"_{digest}"


def _combined_cache_path(data_dir: str | Path | None, variant: str) -> Path:
    base = default_feature_cache_path(variant)
    suffix = _cache_suffix(data_dir)
    if not suffix:
        return base
    return base.with_name(f"{base.stem}{suffix}{base.suffix}")


def _train_cache_path(data_dir: str | Path | None, variant: str) -> Path:
    base = default_train_feature_cache_path(variant)
    suffix = _cache_suffix(data_dir)
    if not suffix:
        return base
    return base.with_name(f"{base.stem}{suffix}{base.suffix}")


def feature_cache_path(
    data_dir: str | Path | None = None, variant: str = "154"
) -> Path:
    """Cache path for train+test features; explicit data dirs get separate files."""
    return _combined_cache_path(data_dir, variant)


def train_feature_cache_path(
    data_dir: str | Path | None = None, variant: str = "154"
) -> Path:
    """Cache path for the train-only features used by training preparation."""
    return _train_cache_path(data_dir, variant)


def _expected_metadata(variant: str, data_key: str, split: str) -> dict:
    return {
        "version": FEATURE_CACHE_VERSION,
        "variant": variant,
        "data_dir": data_key,
        "split": split,
    }


def _metadata(variant: str, data_key: str, split: str) -> str:
    return json.dumps(
        _expected_metadata(variant, data_key, split),
        ensure_ascii=False,
        sort_keys=True,
    )


def _read_metadata(saved: np.lib.npyio.NpzFile) -> dict | None:
    if "metadata" not in saved.files:
        return None
    try:
        raw = saved["metadata"]
        if raw.ndim != 0:
            return None
        metadata = json.loads(str(raw.item()))
    except (TypeError, ValueError, KeyError):
        return None
    return metadata if isinstance(metadata, dict) else None


def _valid_feature_array(array: np.ndarray, width: int) -> bool:
    return (
        array.ndim == 2
        and array.shape[1] == width
        and np.issubdtype(array.dtype, np.floating)
    )


def _valid_labels(labels: np.ndarray, expected_length: int) -> bool:
    return (
        labels.shape == (expected_length,)
        and np.issubdtype(labels.dtype, np.integer)
        and (len(labels) == 0 or (int(labels.min()) >= 0 and int(labels.max()) <= 9))
    )


def _load_combined_cache(
    cache: Path, variant: str, data_key: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if not cache.is_file():
        return None
    width = VARIANT_WIDTHS[variant]
    try:
        with np.load(cache, allow_pickle=False) as saved:
            expected = _expected_metadata(variant, data_key, "train+test")
            if _read_metadata(saved) != expected:
                return None
            f_train = saved["f_train"]
            y_train = saved["y_train"]
            f_test = saved["f_test"]
            y_test = saved["y_test"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if not (
        _valid_feature_array(f_train, width) and _valid_feature_array(f_test, width)
    ):
        return None
    if not (
        _valid_labels(y_train, len(f_train)) and _valid_labels(y_test, len(f_test))
    ):
        return None
    return f_train, y_train.astype(np.uint8), f_test, y_test.astype(np.uint8)


def _load_combined_train_arrays(
    cache: Path, variant: str, data_key: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read only the training arrays from a combined cache (never test arrays)."""
    if not cache.is_file():
        return None
    width = VARIANT_WIDTHS[variant]
    try:
        with np.load(cache, allow_pickle=False) as saved:
            expected = _expected_metadata(variant, data_key, "train+test")
            if _read_metadata(saved) != expected:
                return None
            f_train = saved["f_train"]
            y_train = saved["y_train"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if not _valid_feature_array(f_train, width) or not _valid_labels(
        y_train, len(f_train)
    ):
        return None
    return f_train, y_train.astype(np.uint8)


def _load_train_cache(
    cache: Path, variant: str, data_key: str
) -> tuple[np.ndarray, np.ndarray] | None:
    if not cache.is_file():
        return None
    width = VARIANT_WIDTHS[variant]
    try:
        with np.load(cache, allow_pickle=False) as saved:
            expected = _expected_metadata(variant, data_key, "train")
            if _read_metadata(saved) != expected:
                return None
            f_train = saved["f_train"]
            y_train = saved["y_train"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if not _valid_feature_array(f_train, width) or not _valid_labels(
        y_train, len(f_train)
    ):
        return None
    return f_train, y_train.astype(np.uint8)


def load_or_build_features(
    data_dir: str | Path | None = None,
    *,
    variant: str = "154",
    rebuild: bool = False,
    download: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(F_train, y_train, F_test, y_test)`` with a validated on-disk cache."""
    if variant not in VARIANT_WIDTHS:
        raise ValueError(f"Unknown feature variant: {variant}")
    data_key = _data_key(data_dir)
    cache = _combined_cache_path(data_dir, variant)
    if not rebuild:
        loaded = _load_combined_cache(cache, variant, data_key)
        if loaded is not None:
            return loaded
    x_train, y_train, x_test, y_test = load_mnist(
        data_dir if data_dir is not None else default_data_dir(), download=download
    )
    print(f"Extracting {variant} features for {len(x_train)} training images...")
    f_train = extract_features_batch(x_train, variant)
    print(f"Extracting {variant} features for {len(x_test)} test images...")
    f_test = extract_features_batch(x_test, variant)
    y_train = y_train.astype(np.uint8)
    y_test = y_test.astype(np.uint8)
    save_npz(
        cache,
        compressed=True,
        f_train=f_train,
        y_train=y_train,
        f_test=f_test,
        y_test=y_test,
        metadata=np.array(_metadata(variant, data_key, "train+test")),
    )
    return f_train, y_train, f_test, y_test


def load_or_build_train_features(
    data_dir: str | Path | None = None,
    *,
    variant: str = "154",
    rebuild: bool = False,
    download: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(F_train, y_train)``; never loads test images, features or labels."""
    if variant not in VARIANT_WIDTHS:
        raise ValueError(f"Unknown feature variant: {variant}")
    data_key = _data_key(data_dir)
    if not rebuild:
        loaded = _load_combined_train_arrays(
            _combined_cache_path(data_dir, variant), variant, data_key
        )
        if loaded is not None:
            return loaded
        loaded = _load_train_cache(
            _train_cache_path(data_dir, variant), variant, data_key
        )
        if loaded is not None:
            return loaded
    x_train, y_train = load_train_mnist(
        data_dir if data_dir is not None else default_data_dir(), download=download
    )
    print(f"Extracting {variant} features for {len(x_train)} training images...")
    f_train = extract_features_batch(x_train, variant)
    y_train = y_train.astype(np.uint8)
    save_npz(
        _train_cache_path(data_dir, variant),
        compressed=True,
        f_train=f_train,
        y_train=y_train,
        metadata=np.array(_metadata(variant, data_key, "train")),
    )
    return f_train, y_train


if __name__ == "__main__":
    f_train, y_train, f_test, y_test = load_or_build_features()
    print("train features:", f_train.shape, "test features:", f_test.shape)
    print("first training feature vector:", np.round(f_train[0][:6], 4))
    print("test label of first image:", y_test[0])
