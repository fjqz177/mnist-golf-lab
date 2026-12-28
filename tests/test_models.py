from __future__ import annotations

import numpy as np
import pytest

from mnist_golf.models import (
    CODE_147,
    CODE_154,
    KEY_147,
    KEY_154,
    POWERS,
    TRAINABLE_BYTES,
    byte_weight_matrix,
    describe_sizes,
    predict_from_features,
    run_published_snippet,
)


def test_byte_and_program_sizes():
    sizes = describe_sizes()
    assert sizes["154"] == {
        "program_bytes": 154,
        "program_chars": 154,
        "key_bytes": 57,
        "lines": 3,
    }
    assert sizes["147"] == {
        "program_bytes": 147,
        "program_chars": 147,
        "key_bytes": 54,
        "lines": 3,
    }
    assert len(KEY_154) == 57 and len(KEY_147) == 54
    assert CODE_154.encode("ascii").count(b"\n") == 2
    assert CODE_147.encode("ascii").count(b"\n") == 2
    # Joining "@" with fft is what makes the canonical three-line byte count.
    assert "@fft.irfftn" in CODE_154 and "@fft.irfftn" in CODE_147


def test_weight_generation_matches_published_expression_exactly():
    for key in (KEY_154, KEY_147):
        ours = byte_weight_matrix(key)
        published = np.array([*key]) ** np.c_[11:21]
        assert ours.dtype == np.int64
        assert published.dtype == np.int64
        assert ours.shape == (10, len(key))
        assert np.array_equal(ours, published)
    assert POWERS.tolist() == list(range(11, 21))


def test_int64_wrap_and_off_switch_examples():
    w_plus = byte_weight_matrix(b"+")[:, 0]
    assert w_plus[0] == 929293739471222707
    assert w_plus[1] == 3066142649843473169
    w_at = byte_weight_matrix(b"@")[:, 0]
    assert np.all(w_at == 0)
    w_space = byte_weight_matrix(b" ")[:, 0]
    assert w_space[:2].tolist() == [36028797018963968, 1152921504606846976]
    assert np.all(w_space[2:] == 0)
    # Unsigned residue of signed int64 column.
    unsigned = w_plus.astype(np.uint64)
    assert all(int(unsigned[c]) == pow(ord("+"), 11 + c, 2**64) for c in range(10))


def test_trainable_codebook():
    assert len(TRAINABLE_BYTES) == 93
    assert TRAINABLE_BYTES[0] == 32 and TRAINABLE_BYTES[-1] == 126
    assert ord('"') not in TRAINABLE_BYTES.tolist()
    assert ord("\\") not in TRAINABLE_BYTES.tolist()


def test_vectorized_inference_matches_published_metrics(features_154, features_147, mnist):
    _, y_train, x_test, y_test = mnist
    f154_train, y_train_154, f154_test, y_test_154 = features_154
    f147_train, y_train_147, f147_test, y_test_147 = features_147
    assert np.array_equal(y_train_154, y_train)
    assert np.array_equal(y_train_147, y_train)
    assert np.array_equal(y_test_154, y_test)
    assert np.array_equal(y_test_147, y_test)

    p154_test = predict_from_features(f154_test, byte_weight_matrix(KEY_154))
    p147_test = predict_from_features(f147_test, byte_weight_matrix(KEY_147))
    p154_train = predict_from_features(f154_train, byte_weight_matrix(KEY_154))
    p147_train = predict_from_features(f147_train, byte_weight_matrix(KEY_147))
    assert int((p154_test == y_test).sum()) == 9511
    assert int((p147_test == y_test).sum()) == 9526
    assert int((p154_train == y_train).sum()) == 56731
    assert int((p147_train == y_train).sum()) == 56687


def test_literal_published_snippet_matches_vectorized(features_154, features_147, mnist):
    _, _, x_test, _ = mnist
    f154_test = features_154[2]
    f147_test = features_147[2]
    p154 = predict_from_features(f154_test, byte_weight_matrix(KEY_154))
    p147 = predict_from_features(f147_test, byte_weight_matrix(KEY_147))
    for index in range(3):
        assert run_published_snippet(CODE_154, x_test[index]) == int(p154[index])
        assert run_published_snippet(CODE_147, x_test[index]) == int(p147[index])

