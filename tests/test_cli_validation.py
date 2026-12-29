from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import mnist_golf.independent_search.search as search_module
import mnist_golf.train as train_module


def _valid_x() -> np.ndarray:
    return np.zeros((2, 57), dtype=np.float64)


def _valid_y() -> np.ndarray:
    return np.array([0, 9], dtype=np.int64)


def _x_with(value: float) -> np.ndarray:
    x = _valid_x()
    x[0, 0] = value
    return x


def _write_npz(path: Path, **arrays: np.ndarray) -> Path:
    np.savez(path, **arrays)
    return path


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--trials", "0"], id="zero-trials"),
        pytest.param(["--seed-offset", "-1"], id="negative-seed-offset"),
    ],
)
def test_train_cli_rejects_invalid_numeric_options(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("invalid CLI options must fail before training starts")

    monkeypatch.setattr(train_module, "write_training_npz", fail)
    monkeypatch.setattr(train_module, "run_search", fail)

    with pytest.raises(SystemExit) as excinfo:
        train_module.main(argv)

    assert excinfo.value.code != 0
    assert not (tmp_path / "local").exists()


@pytest.mark.parametrize(
    "option",
    [
        pytest.param(["--trials", "0"], id="zero-trials"),
        pytest.param(["--seed-offset", "-1"], id="negative-seed-offset"),
    ],
)
def test_search_cli_rejects_invalid_numeric_options(
    option: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _write_npz(tmp_path / "data.npz", x=_valid_x(), y=_valid_y())
    monkeypatch.chdir(tmp_path)

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("invalid CLI options must fail before search starts")

    monkeypatch.setattr(search_module, "load_training_npz", fail)
    monkeypatch.setattr(search_module, "train", fail)

    with pytest.raises(SystemExit) as excinfo:
        search_module.main([str(data), *option])

    assert excinfo.value.code != 0
    assert not (tmp_path / "local").exists()


def test_load_training_npz_accepts_valid_arrays_and_returns_int64_labels(
    tmp_path: Path,
) -> None:
    x = np.arange(2 * 57, dtype=np.float64).reshape(2, 57)
    y = np.array([0, 9], dtype=np.int32)
    path = _write_npz(tmp_path / "valid.npz", x=x, y=y)

    loaded_x, loaded_y = search_module.load_training_npz(path)

    assert np.array_equal(loaded_x, x)
    assert loaded_x.dtype == np.float64
    assert np.array_equal(loaded_y, y)
    assert loaded_y.dtype == np.int64


def test_load_training_npz_accepts_train_split_metadata(tmp_path: Path) -> None:
    path = _write_npz(
        tmp_path / "with-split.npz",
        x=_valid_x(),
        y=_valid_y(),
        split=np.array("train"),
    )

    loaded_x, loaded_y = search_module.load_training_npz(path)

    assert np.array_equal(loaded_x, _valid_x())
    assert np.array_equal(loaded_y, _valid_y())


@pytest.mark.parametrize(
    "arrays",
    [
        pytest.param({"y": _valid_y()}, id="missing-x"),
        pytest.param({"x": _valid_x()}, id="missing-y"),
        pytest.param(
            {"x": np.zeros(57, dtype=np.float64), "y": np.array([0], dtype=np.int64)},
            id="x-not-2d",
        ),
        pytest.param(
            {"x": np.zeros((2, 56), dtype=np.float64), "y": _valid_y()},
            id="x-wrong-columns",
        ),
        pytest.param(
            {"x": _valid_x(), "y": np.array([0, 1, 2], dtype=np.int64)},
            id="y-length-mismatch",
        ),
        pytest.param(
            {"x": _valid_x(), "y": np.array([0.0, 9.0], dtype=np.float64)},
            id="y-not-integer",
        ),
        pytest.param(
            {"x": _valid_x(), "y": np.array([-1, 5], dtype=np.int64)},
            id="y-negative",
        ),
        pytest.param(
            {"x": _valid_x(), "y": np.array([0, 10], dtype=np.int64)},
            id="y-above-nine",
        ),
        pytest.param({"x": _x_with(np.nan), "y": _valid_y()}, id="x-nan"),
        pytest.param({"x": _x_with(np.inf), "y": _valid_y()}, id="x-inf"),
        pytest.param(
            {
                "x": np.zeros((0, 57), dtype=np.float64),
                "y": np.zeros((0,), dtype=np.int64),
            },
            id="empty",
        ),
        pytest.param(
            {"x": _valid_x(), "y": _valid_y(), "split": np.array("test")},
            id="test-split-metadata",
        ),
    ],
)
def test_load_training_npz_rejects_invalid_archives(
    tmp_path: Path, arrays: dict[str, np.ndarray]
) -> None:
    path = _write_npz(tmp_path / "invalid.npz", **arrays)

    with pytest.raises(ValueError):
        search_module.load_training_npz(path)
