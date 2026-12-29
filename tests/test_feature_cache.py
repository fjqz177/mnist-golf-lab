from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import mnist_golf.features as features
import mnist_golf.paths as paths_module


def _small_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(154)
    x_train = rng.integers(0, 256, size=(3, 28, 28), dtype=np.uint8)
    y_train = np.array([0, 4, 9], dtype=np.uint8)
    x_test = rng.integers(0, 256, size=(2, 28, 28), dtype=np.uint8)
    y_test = np.array([1, 7], dtype=np.uint8)
    return x_train, y_train, x_test, y_test


def _cache_metadata(
    variant: str,
    data_dir: str | Path,
    split: str,
    *,
    version: int = 2,
) -> np.ndarray:
    return np.array(
        json.dumps(
            {
                "version": version,
                "variant": variant,
                "data_dir": str(Path(data_dir).resolve()),
                "split": split,
            },
            sort_keys=True,
        )
    )


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths_module, "repo_root", lambda: repo)
    return repo


def test_load_or_build_features_writes_and_reuses_combined_cache(
    fake_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x_train, y_train, x_test, y_test = _small_split()
    calls: list[tuple[object, bool]] = []

    def fake_load_mnist(data_dir=None, *, download=False):
        calls.append((data_dir, download))
        return x_train, y_train, x_test, y_test

    monkeypatch.setattr(features, "load_mnist", fake_load_mnist)
    cache = fake_repo / "local" / "cache" / "features_mnist_154.npz"
    assert features.feature_cache_path() == cache

    f_train, loaded_y_train, f_test, loaded_y_test = features.load_or_build_features(
        variant="154"
    )

    assert np.array_equal(f_train, features.extract_features_batch(x_train, "154"))
    assert np.array_equal(f_test, features.extract_features_batch(x_test, "154"))
    assert np.array_equal(loaded_y_train, y_train)
    assert np.array_equal(loaded_y_test, y_test)
    assert f_train.dtype == np.float64 and f_test.dtype == np.float64
    assert cache.is_file()
    assert len(calls) == 1
    assert calls[0] == (fake_repo / "local" / "data" / "raw", False)

    with np.load(cache, allow_pickle=False) as saved:
        assert sorted(saved.files) == [
            "f_test",
            "f_train",
            "metadata",
            "y_test",
            "y_train",
        ]
        metadata = json.loads(str(saved["metadata"].item()))
    assert metadata == {
        "version": features.FEATURE_CACHE_VERSION,
        "variant": "154",
        "data_dir": str((fake_repo / "local" / "data" / "raw").resolve()),
        "split": "train+test",
    }
    assert features.FEATURE_CACHE_VERSION == 2

    again = features.load_or_build_features(variant="154")
    assert len(calls) == 1
    for expected, actual in zip(
        (f_train, loaded_y_train, f_test, loaded_y_test), again, strict=True
    ):
        assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "corruption", ["missing-metadata", "wrong-version", "bad-shape", "missing-test-key"]
)
def test_invalid_combined_cache_is_rebuilt(
    fake_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    x_train, y_train, x_test, y_test = _small_split()
    calls = 0

    def fake_load_mnist(data_dir=None, *, download=False):
        nonlocal calls
        calls += 1
        return x_train, y_train, x_test, y_test

    monkeypatch.setattr(features, "load_mnist", fake_load_mnist)
    f_train, _, f_test, _ = features.load_or_build_features()
    cache = features.feature_cache_path()
    data_dir = fake_repo / "local" / "data" / "raw"
    arrays = {
        "f_train": f_train,
        "y_train": y_train,
        "f_test": f_test,
        "y_test": y_test,
    }
    if corruption == "missing-metadata":
        features.save_npz(cache, compressed=True, **arrays)
    elif corruption == "wrong-version":
        features.save_npz(
            cache,
            compressed=True,
            **arrays,
            metadata=_cache_metadata("154", data_dir, "train+test", version=1),
        )
    elif corruption == "bad-shape":
        arrays["f_train"] = np.zeros((len(x_train), 54), dtype=np.float64)
        features.save_npz(
            cache,
            compressed=True,
            **arrays,
            metadata=_cache_metadata("154", data_dir, "train+test"),
        )
    else:
        features.save_npz(
            cache,
            compressed=True,
            f_train=f_train,
            y_train=y_train,
            f_test=f_test,
            metadata=_cache_metadata("154", data_dir, "train+test"),
        )
    assert calls == 1

    rebuilt = features.load_or_build_features(variant="154")

    assert calls == 2
    assert np.array_equal(rebuilt[0], f_train)
    assert np.array_equal(rebuilt[1], y_train)
    assert np.array_equal(rebuilt[2], f_test)
    assert np.array_equal(rebuilt[3], y_test)
    with np.load(cache, allow_pickle=False) as saved:
        assert sorted(saved.files) == [
            "f_test",
            "f_train",
            "metadata",
            "y_test",
            "y_train",
        ]
        metadata = json.loads(str(saved["metadata"].item()))
    assert metadata["version"] == features.FEATURE_CACHE_VERSION
    assert metadata["split"] == "train+test"


def test_explicit_data_dir_gets_isolated_cache_file(
    fake_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x_train, y_train, x_test, y_test = _small_split()
    calls: list[object] = []

    def fake_load_mnist(data_dir=None, *, download=False):
        calls.append(data_dir)
        return x_train, y_train, x_test, y_test

    monkeypatch.setattr(features, "load_mnist", fake_load_mnist)
    default_cache = features.feature_cache_path(variant="154")
    other_dir = tmp_path / "other"
    other_cache = features.feature_cache_path(other_dir, variant="154")

    assert default_cache == fake_repo / "local" / "cache" / "features_mnist_154.npz"
    assert other_cache != default_cache
    assert other_cache.parent == default_cache.parent
    assert other_cache.name.startswith("features_mnist_154_")
    assert other_cache.suffix == ".npz"
    assert features.feature_cache_path(tmp_path / "another") != other_cache
    assert features.train_feature_cache_path(other_dir, variant="154") != (
        features.train_feature_cache_path(variant="154")
    )

    features.load_or_build_features(variant="154")
    features.load_or_build_features(data_dir=other_dir, variant="154")
    assert len(calls) == 2
    assert default_cache.is_file() and other_cache.is_file()

    features.load_or_build_features(variant="154")
    features.load_or_build_features(data_dir=other_dir, variant="154")
    assert len(calls) == 2


def test_train_only_loader_never_reads_test_split(
    fake_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x_train, y_train, _, _ = _small_split()
    calls: list[tuple[object, bool]] = []

    def fake_load_train_mnist(data_dir=None, *, download=False):
        calls.append((data_dir, download))
        return x_train, y_train

    def fail_load_mnist(*args: object, **kwargs: object) -> None:
        raise AssertionError("load_mnist (train+test) must not be called")

    monkeypatch.setattr(features, "load_train_mnist", fake_load_train_mnist)
    monkeypatch.setattr(features, "load_mnist", fail_load_mnist)

    cache = fake_repo / "local" / "cache" / "features_mnist_154_train.npz"
    assert features.train_feature_cache_path(variant="154") == cache

    f_train, loaded_y_train = features.load_or_build_train_features(variant="154")

    assert np.array_equal(f_train, features.extract_features_batch(x_train, "154"))
    assert np.array_equal(loaded_y_train, y_train)
    assert f_train.shape == (3, 57)
    assert cache.is_file()
    assert not features.feature_cache_path(variant="154").exists()
    assert len(calls) == 1
    assert calls[0] == (fake_repo / "local" / "data" / "raw", False)

    with np.load(cache, allow_pickle=False) as saved:
        assert sorted(saved.files) == ["f_train", "metadata", "y_train"]
        metadata = json.loads(str(saved["metadata"].item()))
    assert metadata == {
        "version": features.FEATURE_CACHE_VERSION,
        "variant": "154",
        "data_dir": str((fake_repo / "local" / "data" / "raw").resolve()),
        "split": "train",
    }

    again_f, again_y = features.load_or_build_train_features(variant="154")
    assert len(calls) == 1
    assert np.array_equal(again_f, f_train)
    assert np.array_equal(again_y, loaded_y_train)


def test_train_cache_without_metadata_is_rebuilt(
    fake_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x_train, y_train, _, _ = _small_split()
    calls = 0

    def fake_load_train_mnist(data_dir=None, *, download=False):
        nonlocal calls
        calls += 1
        return x_train, y_train

    monkeypatch.setattr(features, "load_train_mnist", fake_load_train_mnist)
    cache = features.train_feature_cache_path()
    cache.parent.mkdir(parents=True)
    features.save_npz(
        cache,
        f_train=np.zeros((len(x_train), 57), dtype=np.float64),
        y_train=y_train,
    )

    f_train, loaded_y_train = features.load_or_build_train_features()

    assert calls == 1
    assert np.array_equal(f_train, features.extract_features_batch(x_train, "154"))
    assert np.array_equal(loaded_y_train, y_train)
    with np.load(cache, allow_pickle=False) as saved:
        assert "metadata" in saved.files


def test_train_loader_reads_only_train_keys_from_combined_cache(
    fake_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x_train, y_train, _, _ = _small_split()
    f_train = features.extract_features_batch(x_train, "154")
    cache = features.feature_cache_path(variant="154")
    cache.parent.mkdir(parents=True)
    features.save_npz(
        cache,
        compressed=True,
        f_train=f_train,
        y_train=y_train,
        metadata=_cache_metadata(
            "154", fake_repo / "local" / "data" / "raw", "train+test"
        ),
    )

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("training loader must use cached training arrays")

    monkeypatch.setattr(features, "load_train_mnist", fail)
    monkeypatch.setattr(features, "load_mnist", fail)

    loaded_f, loaded_y = features.load_or_build_train_features(variant="154")

    assert np.array_equal(loaded_f, f_train)
    assert np.array_equal(loaded_y, y_train)
    assert not features.train_feature_cache_path(variant="154").exists()
    with np.load(cache, allow_pickle=False) as saved:
        assert sorted(saved.files) == ["f_train", "metadata", "y_train"]
