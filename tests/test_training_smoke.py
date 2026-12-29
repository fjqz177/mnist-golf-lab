from __future__ import annotations

import shutil

import numpy as np
import pytest

from mnist_golf.independent_search.prepare import write_training_npz


def test_codebook_and_prepare_only_training(tmp_path):
    from mnist_golf.independent_search.blocks import codebook

    chars, code = codebook()
    assert len(chars) == 93
    assert code.shape == (93, 10)
    assert chars[0] == 32 and chars[-1] == 126
    target = write_training_npz(tmp_path / "train")
    assert target == tmp_path / "train"
    assert target.exists()
    assert not (tmp_path / "train.npz").exists()
    with np.load(target) as data:
        assert data.files == ["x", "y"]
        assert data["x"].shape == (60000, 57)
        assert data["y"].shape == (60000,)
        assert data["x"].dtype == np.float64
        assert data["y"].dtype == np.int64
        # Keys prove no test-set arrays were written.
        assert "f_test" not in data.files and "x_test" not in data.files


@pytest.mark.skipif(shutil.which("g++") is None, reason="C++ compiler not installed")
def test_shared_search_engine_compiles_and_loads():
    from mnist_golf.independent_search.blocks import build_engine

    engine = build_engine()
    assert engine is not None
    assert hasattr(engine, "anneal") and hasattr(engine, "block")
