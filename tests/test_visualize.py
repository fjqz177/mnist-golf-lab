from __future__ import annotations

import numpy as np
import pytest

import mnist_golf.paths as paths_module
from mnist_golf import visualize
from mnist_golf.models import (
    KEY_147,
    KEY_154,
    byte_weight_matrix,
    predict_from_features,
)

# Importing visualize selects the Agg backend before pyplot is used.
import matplotlib.pyplot as plt


def test_load_own_trained_key_reads_committed_key(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    key_path = fake_repo / "results" / "own_train" / "key.bin"
    key_path.parent.mkdir(parents=True)
    key_path.write_bytes(b"a" * 57)
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)

    assert visualize.load_own_trained_key() == b"a" * 57


def test_load_own_trained_key_fails_loudly_when_missing(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)

    with pytest.raises(FileNotFoundError, match="Trained key not found"):
        visualize.load_own_trained_key()


def test_figure_dir_creates_and_returns_default_figures_directory(
    tmp_path, monkeypatch
):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)

    figures = visualize.figure_dir()

    expected = fake_repo / "results" / "figures"
    assert figures == expected
    assert figures.is_dir()


def _prepare_load_predictions(monkeypatch, tmp_path, *, key_loader=None):
    n = 3
    f154 = np.arange(n * 57, dtype=np.float64).reshape(n, 57)
    f147 = np.arange(n * 54, dtype=np.float64).reshape(n, 54)
    x_test = np.zeros((n, 28, 28), dtype=np.uint8)
    cache = tmp_path / "jelly_predictions.npy"
    np.save(cache, np.array([1, 2, 3], dtype=np.int16))
    monkeypatch.setattr(visualize, "default_jelly_predictions_path", lambda: cache)

    calls: list[tuple[np.ndarray, tuple[int, ...], int]] = []

    def fake_verify(predictions, images, *, count=8):
        calls.append((np.asarray(predictions).copy(), np.asarray(images).shape, count))

    monkeypatch.setattr(visualize, "verify_prediction_sample", fake_verify)
    if key_loader is None:
        monkeypatch.setattr(visualize, "load_own_trained_key", lambda: b"a" * 57)
    else:
        monkeypatch.setattr(visualize, "load_own_trained_key", key_loader)
    return f154, f147, x_test, calls


def test_load_predictions_returns_all_four_models(tmp_path, monkeypatch):
    f154, f147, x_test, calls = _prepare_load_predictions(monkeypatch, tmp_path)

    predictions = visualize.load_predictions(f154, f147, x_test)

    assert set(predictions) == {
        "cranmer_154",
        "challenger_147",
        "jelly_130",
        "own_trained_154",
    }
    assert np.array_equal(
        predictions["cranmer_154"],
        predict_from_features(f154, byte_weight_matrix(KEY_154)),
    )
    assert np.array_equal(
        predictions["challenger_147"],
        predict_from_features(f147, byte_weight_matrix(KEY_147)),
    )
    assert predictions["jelly_130"].dtype == np.int16
    assert predictions["jelly_130"].tolist() == [1, 2, 3]
    assert np.array_equal(
        predictions["own_trained_154"],
        predict_from_features(f154, byte_weight_matrix(b"a" * 57)),
    )
    assert len(calls) == 1
    assert calls[0][0].tolist() == [1, 2, 3]
    assert calls[0][1] == (3, 28, 28)
    assert calls[0][2] == 8


def test_load_predictions_does_not_skip_missing_trained_key(tmp_path, monkeypatch):
    def missing_key():
        raise FileNotFoundError("Trained key not found: missing")

    f154, f147, x_test, _ = _prepare_load_predictions(
        monkeypatch, tmp_path, key_loader=missing_key
    )

    with pytest.raises(FileNotFoundError, match="Trained key not found"):
        visualize.load_predictions(f154, f147, x_test)


def test_draw_confusions_layout_and_overflow():
    fig, axes = plt.subplots(2, 2)
    try:
        y_test = np.array([0, 1, 2])
        predictions = {
            "alpha": np.array([0, 1, 2]),
            "beta": np.array([0, 2, 2]),
            "gamma": np.array([1, 1, 2]),
        }

        visualize.draw_confusions(axes, y_test, predictions)

        assert axes[1, 1].get_visible() is False
        for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
            assert ax.get_visible() is True
            assert ax.get_title()
        assert axes[0, 0].get_title().startswith("alpha:")
        assert axes[0, 1].get_title().startswith("beta:")
        assert axes[1, 0].get_title().startswith("gamma:")

        too_many = {f"model_{index}": np.array([0, 1, 2]) for index in range(5)}
        with pytest.raises(ValueError, match="at most 4"):
            visualize.draw_confusions(axes, y_test, too_many)
    finally:
        plt.close(fig)
