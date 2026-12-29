from __future__ import annotations

import gzip
import hashlib
import io
import struct
from pathlib import Path

import numpy as np
import pytest

import mnist_golf.data as data_module
from mnist_golf.data import (
    MNIST_FILES,
    download_mnist,
    load_mnist,
    load_train_mnist,
)
from mnist_golf.features import (
    derivatives,
    extract_features_one,
    product_map,
    transformed_map,
)


def _image_idx_bytes(images: np.ndarray) -> bytes:
    count, rows, cols = images.shape
    return struct.pack(">IIII", 2051, count, rows, cols) + images.tobytes()


def _label_idx_bytes(labels: np.ndarray) -> bytes:
    return struct.pack(">II", 2049, len(labels)) + labels.tobytes()


def _write_gzip_idx(path: Path, raw: bytes) -> str:
    payload = gzip.compress(raw, mtime=0)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _write_fake_train(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[np.ndarray, np.ndarray]:
    images = np.zeros((3, 28, 28), dtype=np.uint8)
    images[0, 0, 0] = 1
    images[1, 10, 10] = 127
    images[2, 27, 27] = 255
    labels = np.array([1, 4, 9], dtype=np.uint8)

    files = dict(MNIST_FILES)
    files["train-images-idx3-ubyte.gz"] = {
        **files["train-images-idx3-ubyte.gz"],
        "sha256": _write_gzip_idx(
            root / "train-images-idx3-ubyte.gz", _image_idx_bytes(images)
        ),
    }
    files["train-labels-idx1-ubyte.gz"] = {
        **files["train-labels-idx1-ubyte.gz"],
        "sha256": _write_gzip_idx(
            root / "train-labels-idx1-ubyte.gz", _label_idx_bytes(labels)
        ),
    }
    monkeypatch.setattr(data_module, "MNIST_FILES", files)
    return images, labels


def test_mnist_shapes_and_first_labels(mnist):
    x_train, y_train, x_test, y_test = mnist
    assert x_train.shape == (60000, 28, 28)
    assert x_test.shape == (10000, 28, 28)
    assert y_train.shape == (60000,) and y_test.shape == (10000,)
    assert x_train.dtype == np.uint8 and x_test.dtype == np.uint8
    assert y_test[:10].tolist() == [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
    assert np.unique(y_train).tolist() == list(range(10))


def test_derivative_tensor_structure(mnist):
    image = mnist[2][0]
    first, second = derivatives(image)
    assert first.shape == (2, 28, 28)
    assert second.shape == (3, 2, 28, 28)
    assert product_map(image).shape == (3, 2, 28, 28)
    assert transformed_map(image).shape == (3, 2, 28, 54)
    # The second gradient's axis-0 finite difference duplicates one channel
    # and equals G[1] - G[0].
    assert np.array_equal(second[0, 0], second[0, 1])
    assert np.allclose(second[0, 0], first[1] - first[0])
    # Interior mixed partials agree regardless of difference order.
    assert np.allclose(second[1, 1], second[2, 0])


def test_irfftn_is_four_axis_and_54_long(mnist):
    z = product_map(mnist[2][0])
    y = np.fft.irfftn(z)
    assert y.shape == (3, 2, 28, 54)
    assert np.allclose(y, np.fft.irfftn(z, axes=(0, 1, 2, 3)))
    # It is NOT the 2-D transform of the last two axes.
    assert not np.allclose(y, np.fft.irfftn(z, axes=(2, 3)))
    # Exact decomposition documented in docs/02-math.md.
    c = np.fft.ifftn(z, axes=(0, 1, 2))
    expected = np.fft.irfft(c, n=54, axis=-1)
    assert np.allclose(y, expected, atol=1e-9)


def test_closed_form_irfft_formula(mnist):
    c = np.fft.ifftn(product_map(mnist[2][0]), axes=(0, 1, 2))
    y = np.fft.irfft(c, n=54, axis=-1)
    n = np.arange(54)
    total = (
        np.real(c[..., 0])[..., None] + ((-1.0) ** n) * np.real(c[..., 27])[..., None]
    )
    for k in range(1, 27):
        total = total + 2 * np.real(
            c[..., k][..., None] * np.exp(2j * np.pi * k * n / 54)
        )
    assert np.allclose(total / 54, y, atol=1e-9)


def test_feature_selection_mapping_and_147_inclusion(mnist, features_154, features_147):
    image = mnist[2][0]
    _, second = derivatives(image)
    y = np.fft.irfftn(image * second)
    yt = y.T  # (n=54, r=28, beta=2, alpha=3)
    # C-order: index = 168*n + 6*r + 3*beta + alpha before row truncation.
    full = np.array(
        [
            yt[n, r, beta, alpha]
            for n in range(4)
            for r in range(3)
            for beta in range(2)
            for alpha in range(3)
        ]
    )
    selected54 = np.array(
        [
            yt[n, r, beta, alpha]
            for n in range(3)
            for r in range(3)
            for beta in range(2)
            for alpha in range(3)
        ]
    )
    assert np.array_equal(extract_features_one(image, "154"), full[:57])
    assert np.array_equal(extract_features_one(image, "147"), selected54)
    assert np.array_equal(selected54, full[:54])
    assert np.allclose(extract_features_one(image, "154"), features_154[2][0])
    assert np.allclose(extract_features_one(image, "147"), features_147[2][0])

    f154_train, _, f154_test, _ = features_154
    f147_train, _, f147_test, _ = features_147
    assert np.array_equal(f154_train[:, :54], f147_train)
    assert np.array_equal(f154_test[:, :54], f147_test)
    assert f154_train.shape == (60000, 57)
    assert f147_train.shape == (60000, 54)


def test_load_train_mnist_reads_only_training_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images, labels = _write_fake_train(tmp_path, monkeypatch)

    assert not (tmp_path / "t10k-images-idx3-ubyte.gz").exists()
    loaded_images, loaded_labels = load_train_mnist(tmp_path)

    assert loaded_images.shape == images.shape
    assert loaded_images.dtype == np.uint8
    assert np.array_equal(loaded_images, images)
    assert loaded_labels.dtype == np.uint8
    assert np.array_equal(loaded_labels, labels)
    with pytest.raises(FileNotFoundError):
        load_mnist(tmp_path)


def test_download_mnist_recovers_corrupt_training_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payloads = {
        "train-images-idx3-ubyte.gz": b"verified train images payload",
        "train-labels-idx1-ubyte.gz": b"verified train labels payload",
    }
    files = dict(MNIST_FILES)
    for filename, payload in payloads.items():
        files[filename] = {
            **files[filename],
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        (tmp_path / filename).write_bytes(b"corrupted " + filename.encode("ascii"))
    monkeypatch.setattr(data_module, "MNIST_FILES", files)

    calls: list[str] = []

    def fake_urlopen(url: str, timeout: float = 0.0) -> io.BytesIO:
        calls.append(url)
        assert timeout == data_module.DOWNLOAD_TIMEOUT_SECONDS
        filename = url.rsplit("/", 1)[-1]
        return io.BytesIO(payloads[filename])

    monkeypatch.setattr(data_module.urllib.request, "urlopen", fake_urlopen)

    result = download_mnist(tmp_path, splits=("train",))

    assert result == tmp_path
    for filename, payload in payloads.items():
        assert (tmp_path / filename).read_bytes() == payload
    assert len(calls) == 2
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(payloads)
    assert not (tmp_path / "t10k-images-idx3-ubyte.gz").exists()
    assert not (tmp_path / "t10k-labels-idx1-ubyte.gz").exists()
    assert [path.name for path in tmp_path.iterdir() if ".part" in path.name] == []

    download_mnist(tmp_path, splits=("train",))
    assert len(calls) == 2
