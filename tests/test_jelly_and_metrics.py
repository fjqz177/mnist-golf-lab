from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import mnist_golf.evaluate as evaluate_module
import mnist_golf.jelly as jelly_module
from mnist_golf.data import repo_root
from mnist_golf.evaluate import evaluate
from mnist_golf.jelly import (
    JELLY_130,
    decode_jelly_bytes,
    describe,
    predict_many,
    predict_one,
    scores_one,
    validate_predictions,
    verify_prediction_sample,
)


def test_jelly_130_counts_and_type():
    info = describe()
    assert info["jelly_chars"] == 130
    assert info["jelly_codepage_bytes"] == 130
    assert info["utf8_bytes"] == 242
    raw = decode_jelly_bytes()
    assert len(raw) == 130
    with pytest.raises(SyntaxError):
        compile(JELLY_130, "<jelly-130>", "exec")


def test_jelly_predictions_match_full_evaluation_cache(mnist):
    x_train, _, x_test, y_test = mnist
    cache = repo_root() / "results" / "jelly_130_predictions.npy"
    assert cache.exists(), "Run `python -m mnist_golf.evaluate` first"
    saved = np.load(cache).astype(np.int64)
    assert saved.shape == (10000,)
    assert int((saved == y_test).sum()) == 9666
    sample = predict_many(x_test[:8])
    assert np.array_equal(sample.astype(np.int64), saved[:8])
    assert sample[0] == 7
    # The nested 28x28 list shape is required by this Jelly program.
    assert predict_one(x_test[0]) == int(saved[0])


def test_jelly_scores_one_matches_published_argmax(mnist):
    _, _, x_test, _ = mnist
    for image in x_test[:3]:
        scores = scores_one(image)
        assert scores.shape == (10,)
        assert np.all(np.isfinite(scores))
        assert int(np.argmax(scores)) == predict_one(image)


def test_evaluate_end_to_end(features_154, features_147, mnist):
    metrics = evaluate(jelly_mode="auto")
    models = metrics["models"]
    assert models["cranmer_154"]["program_bytes"] == 154
    assert models["cranmer_154"]["test_correct"] == 9511
    assert models["cranmer_154"]["test_accuracy_percent"] == 95.11
    assert models["challenger_147"]["program_bytes"] == 147
    assert models["challenger_147"]["test_correct"] == 9526
    assert models["challenger_147"]["test_accuracy_percent"] == 95.26
    assert models["jelly_130"]["program_codepage_bytes"] == 130
    assert models["jelly_130"]["utf8_bytes"] == 242
    assert models["jelly_130"]["test_correct"] == 9666
    assert models["jelly_130"]["test_accuracy_percent"] == 96.66
    own = models["own_trained_154"]
    assert own["program_bytes"] == 154
    assert own["key_bytes"] == 57
    assert own["train_correct"] == 56647
    assert own["train_total"] == 60000
    assert own["train_accuracy_percent"] == 94.4117
    assert own["test_correct"] == 9476
    assert own["test_total"] == 10000
    assert own["test_accuracy_percent"] == 94.76
    assert Path(own["key_path"]).as_posix() == "results/own_train/key.bin"
    assert metrics["dataset"]["train_images"] == 60000
    assert metrics["dataset"]["test_images"] == 10000
    saved = json.loads(
        (repo_root() / "results" / "metrics.json").read_text(encoding="utf-8")
    )
    for name in ("cranmer_154", "challenger_147", "jelly_130", "own_trained_154"):
        assert saved["models"][name]["test_correct"] == models[name]["test_correct"]


def test_own_trained_key_artifact_if_present(mnist, features_154):
    path = repo_root() / "results" / "own_train" / "key.bin"
    assert path.is_file(), "independent training artifact is required"
    from mnist_golf.models import byte_weight_matrix, predict_from_features

    key = path.read_bytes()
    assert len(key) == 57
    f_train, y_train, f_test, y_test = features_154
    p_train = predict_from_features(f_train, byte_weight_matrix(key))
    p_test = predict_from_features(f_test, byte_weight_matrix(key))
    assert int((p_train == mnist[1]).sum()) == 56647
    assert int((p_test == mnist[3]).sum()) == 9476
    summary = json.loads(
        (path.parent / "training_summary.json").read_text(encoding="utf-8")
    )
    assert summary["key_utf8"].encode("ascii") == key
    assert summary["key_bytes"] == 57


def test_validate_predictions_returns_int16():
    predictions = np.array([0, 3, 9, 1], dtype=np.int64)

    result = validate_predictions(predictions, expected_length=4)

    assert result.dtype == np.int16
    assert result.tolist() == [0, 3, 9, 1]
    already_int16 = np.array([7, 2], dtype=np.int16)
    assert validate_predictions(already_int16, expected_length=2).dtype == np.int16


@pytest.mark.parametrize(
    ("predictions", "expected_length", "match"),
    [
        (np.array([1, 2, 3], dtype=np.int16), 4, "must have shape"),
        (np.array([1.0, 2.0], dtype=np.float64), 2, "must be integers"),
        (np.array([-1, 2], dtype=np.int16), 2, "digits in 0..9"),
        (np.array([0, 10], dtype=np.int16), 2, "digits in 0..9"),
    ],
    ids=["wrong_length", "float_dtype", "negative", "too_large"],
)
def test_validate_predictions_rejects_invalid_cache(
    predictions, expected_length, match
):
    with pytest.raises(ValueError, match=match):
        validate_predictions(predictions, expected_length=expected_length)


def test_verify_prediction_sample_accepts_matching_cache(monkeypatch):
    images = np.zeros((4, 28, 28), dtype=np.uint8)
    predictions = np.array([1, 2, 3, 4], dtype=np.int16)
    calls: list[np.ndarray] = []

    def fake_predict_many(batch):
        calls.append(np.asarray(batch).copy())
        return predictions[: len(batch)]

    monkeypatch.setattr(jelly_module, "predict_many", fake_predict_many)

    verify_prediction_sample(predictions, images)

    assert len(calls) == 1
    assert calls[0].shape == (4, 28, 28)


def test_verify_prediction_sample_rejects_stale_cache(monkeypatch):
    images = np.zeros((4, 28, 28), dtype=np.uint8)
    predictions = np.array([1, 2, 3, 4], dtype=np.int16)

    def fake_predict_many(batch):
        return np.array([1, 2, 3, 5], dtype=np.int16)[: len(batch)]

    monkeypatch.setattr(jelly_module, "predict_many", fake_predict_many)

    with pytest.raises(ValueError, match="Jelly prediction cache"):
        verify_prediction_sample(predictions, images)


def test_find_trained_key_default_is_required(tmp_path, monkeypatch):
    missing = tmp_path / "missing" / "key.bin"
    monkeypatch.setattr(evaluate_module, "default_trained_key_path", lambda: missing)

    with pytest.raises(FileNotFoundError, match="Trained key not found"):
        evaluate_module._find_trained_key(None)


def test_read_trained_key_rejects_invalid_bytes(tmp_path):
    wrong_length = tmp_path / "short.bin"
    wrong_length.write_bytes(b"a" * 56)
    with pytest.raises(ValueError, match="must be 57 bytes"):
        evaluate_module._read_trained_key(wrong_length)

    outside_codebook = tmp_path / "bad.bin"
    outside_codebook.write_bytes(b'"' + b"a" * 56)
    with pytest.raises(ValueError, match="93-byte printable ASCII codebook"):
        evaluate_module._read_trained_key(outside_codebook)


def _patch_fake_evaluate_inputs(monkeypatch):
    n_train, n_test = 3, 25
    x_train = np.zeros((n_train, 28, 28), dtype=np.uint8)
    y_train = np.zeros(n_train, dtype=np.uint8)
    x_test = np.zeros((n_test, 28, 28), dtype=np.uint8)
    y_test = np.zeros(n_test, dtype=np.uint8)
    features = {
        "154": (
            np.zeros((n_train, 57), dtype=np.float64),
            np.zeros((n_test, 57), dtype=np.float64),
        ),
        "147": (
            np.zeros((n_train, 54), dtype=np.float64),
            np.zeros((n_test, 54), dtype=np.float64),
        ),
    }

    monkeypatch.setattr(
        evaluate_module,
        "load_mnist",
        lambda *args, **kwargs: (x_train, y_train, x_test, y_test),
    )

    def fake_load_or_build_features(*args, **kwargs):
        variant = kwargs.get("variant", args[0] if args else "154")
        f_train, f_test = features[variant]
        return f_train, y_train, f_test, y_test

    monkeypatch.setattr(
        evaluate_module, "load_or_build_features", fake_load_or_build_features
    )
    monkeypatch.setattr(
        evaluate_module,
        "predict_from_features",
        lambda f, weights: np.zeros(len(f), dtype=np.int64),
    )
    monkeypatch.setattr(evaluate_module, "run_published_snippet", lambda code, image: 0)


def _write_fake_evaluate_artifacts(tmp_path, cache_values):
    key_path = tmp_path / "key.bin"
    key_path.write_bytes(b"a" * 57)
    cache_path = tmp_path / "jelly_predictions.npy"
    np.save(cache_path, cache_values)
    return key_path, cache_path


@pytest.mark.parametrize(
    ("cache_values", "match"),
    [
        (np.zeros(24, dtype=np.int16), "must have shape"),
        (np.zeros(25, dtype=np.float64), "must be integers"),
        (np.r_[np.zeros(24, dtype=np.int16), 10], "digits in 0..9"),
    ],
    ids=["wrong_length", "float_dtype", "out_of_range"],
)
def test_evaluate_auto_mode_rejects_invalid_jelly_cache(
    tmp_path, monkeypatch, cache_values, match
):
    _patch_fake_evaluate_inputs(monkeypatch)
    key_path, cache_path = _write_fake_evaluate_artifacts(tmp_path, cache_values)

    with pytest.raises(ValueError, match=match):
        evaluate(jelly_mode="auto", jelly_cache=cache_path, trained_key=key_path)


def test_evaluate_auto_mode_verifies_cached_jelly_sample(tmp_path, monkeypatch):
    _patch_fake_evaluate_inputs(monkeypatch)
    key_path, cache_path = _write_fake_evaluate_artifacts(
        tmp_path, np.zeros(25, dtype=np.int16)
    )
    calls = []

    def fake_verify(predictions, images, *, count=8):
        calls.append((predictions.copy(), images.shape, count))
        raise ValueError("Jelly prediction sample mismatch")

    monkeypatch.setattr(evaluate_module, "verify_prediction_sample", fake_verify)

    with pytest.raises(ValueError, match="Jelly prediction sample mismatch"):
        evaluate(jelly_mode="auto", jelly_cache=cache_path, trained_key=key_path)

    assert len(calls) == 1
    assert calls[0][0].dtype == np.int16
    assert calls[0][1] == (25, 28, 28)
    assert calls[0][2] == 8
