from __future__ import annotations

from pathlib import Path

import pytest

from mnist_golf.data import repo_root
from mnist_golf.evaluate import _find_trained_key, _read_trained_key
from mnist_golf.paths import default_output_path


def test_default_output_path_uses_repo_root_regardless_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert default_output_path(None, "results", "metrics.json") == (
        repo_root() / "results" / "metrics.json"
    )


def test_explicit_output_path_stays_relative_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    path = default_output_path("out/metrics.json", "results", "metrics.json")

    assert path == Path("out/metrics.json")
    assert path.resolve() == tmp_path / "out" / "metrics.json"


def test_explicit_trained_key_missing_or_wrong_length_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="Trained key not found"):
        _find_trained_key(str(tmp_path / "missing.bin"))

    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"short")
    with pytest.raises(ValueError, match="must be 57 bytes"):
        _read_trained_key(bad)

    good = tmp_path / "good.bin"
    good.write_bytes(b"a" * 57)
    assert _read_trained_key(good) == b"a" * 57
