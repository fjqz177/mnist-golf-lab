from __future__ import annotations

import json

import numpy as np
import pytest

from mnist_golf.data import repo_root
from mnist_golf.evaluate import evaluate
from mnist_golf.jelly import (
    JELLY_130,
    decode_jelly_bytes,
    describe,
    predict_many,
    predict_one,
    scores_one,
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
    assert metrics["dataset"]["train_images"] == 60000
    assert metrics["dataset"]["test_images"] == 10000
    saved = json.loads(
        (repo_root() / "results" / "metrics.json").read_text(encoding="utf-8")
    )
    for name in ("cranmer_154", "challenger_147", "jelly_130"):
        assert saved["models"][name]["test_correct"] == models[name]["test_correct"]


def test_own_trained_key_artifact_if_present(mnist, features_154):
    path = repo_root() / "artifacts" / "own_train" / "key.bin"
    if not path.exists():
        pytest.skip("independent training artifact not present")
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
