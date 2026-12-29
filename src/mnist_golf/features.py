"""The 57 hand-crafted features used by the 154- and 147-byte classifiers.

The array shape produced by ``np.fft.irfftn`` is a common source of confusion:
with no ``s=`` argument, the final axis is treated as a half-spectrum of length
28, so the real inverse transform has length ``2 * (28 - 1) = 54``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import default_data_dir, load_mnist, repo_root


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
    image = np.asarray(image)
    if image.shape != (28, 28):
        raise ValueError(f"Expected a 28x28 image, got {image.shape}")
    transformed_t = np.fft.irfftn(image * np.gradient(np.gradient(image))).T
    if variant == "154":
        return np.asarray(transformed_t[:, :3].flat[:57])
    if variant == "147":
        return np.asarray(transformed_t[:3, :3].flat)
    raise ValueError(f"Unknown feature variant: {variant}")


def extract_features_batch(images: np.ndarray, variant: str = "154") -> np.ndarray:
    """Apply :func:`extract_features_one` independently to every image."""
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError(f"Expected shape (N, 28, 28), got {images.shape}")
    width = 57 if variant == "154" else 54 if variant == "147" else None
    if width is None:
        raise ValueError(f"Unknown feature variant: {variant}")
    out = np.empty((len(images), width), dtype=np.float64)
    for index, image in enumerate(images):
        out[index] = extract_features_one(image, variant)
    return out


def feature_cache_path(
    data_dir: str | Path | None = None, variant: str = "154"
) -> Path:
    return repo_root() / "local" / "cache" / f"features_mnist_{variant}.npz"


def load_or_build_features(
    data_dir: str | Path | None = None,
    *,
    variant: str = "154",
    rebuild: bool = False,
    download: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(F_train, y_train, F_test, y_test)`` with an on-disk cache."""
    cache = feature_cache_path(data_dir, variant)
    if cache.exists() and not rebuild:
        saved = np.load(cache)
        return saved["f_train"], saved["y_train"], saved["f_test"], saved["y_test"]

    x_train, y_train, x_test, y_test = load_mnist(
        data_dir if data_dir is not None else default_data_dir(), download=download
    )
    print(f"Extracting {variant} features for 60,000 training images...")
    f_train = extract_features_batch(x_train, variant)
    print(f"Extracting {variant} features for 10,000 test images...")
    f_test = extract_features_batch(x_test, variant)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        f_train=f_train,
        y_train=y_train.astype(np.uint8),
        f_test=f_test,
        y_test=y_test.astype(np.uint8),
    )
    return f_train, y_train, f_test, y_test


if __name__ == "__main__":
    f_train, y_train, f_test, y_test = load_or_build_features()
    print("train features:", f_train.shape, "test features:", f_test.shape)
    print("first training feature vector:", np.round(f_train[0][:6], 4))
    print("test label of first image:", y_test[0])
