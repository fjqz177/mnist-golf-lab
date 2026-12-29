from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import mnist_golf.evaluate as evaluate_module
import mnist_golf.independent_search.search as search_module
import mnist_golf.paths as paths_module
import mnist_golf.train as train_module
from mnist_golf.data import repo_root
from mnist_golf.evaluate import _find_trained_key, _read_trained_key, evaluate
from mnist_golf.paths import resolve_cli_path


def test_resolve_cli_path_uses_repo_root_for_omitted_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert resolve_cli_path(None, "results", "metrics.json") == (
        repo_root() / "results" / "metrics.json"
    )


def test_explicit_output_path_stays_relative_to_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    path = resolve_cli_path("out/metrics.json", "results", "metrics.json")

    assert path == Path("out/metrics.json")
    assert path.resolve() == tmp_path / "out" / "metrics.json"


def test_explicit_trained_key_missing_or_wrong_length_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="Trained key not found"):
        _find_trained_key(tmp_path / "missing.bin")

    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"short")
    with pytest.raises(ValueError, match="must be 57 bytes"):
        _read_trained_key(bad)

    good = tmp_path / "good.bin"
    good.write_bytes(b"a" * 57)
    assert _read_trained_key(good) == b"a" * 57


def test_evaluate_rejects_bad_trained_key_before_loading_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_load_mnist(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "load_mnist should not be called for an invalid trained key"
        )

    monkeypatch.setattr(evaluate_module, "load_mnist", fail_load_mnist)

    with pytest.raises(FileNotFoundError, match="Trained key not found"):
        evaluate(jelly_mode="skip", trained_key=tmp_path / "missing.bin")

    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"short")
    with pytest.raises(ValueError, match="must be 57 bytes"):
        evaluate(jelly_mode="skip", trained_key=bad)


def test_evaluate_cli_anchors_default_and_keeps_explicit_relative_to_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)
    monkeypatch.setattr(evaluate_module, "evaluate", lambda **kwargs: {"models": {}})

    evaluate_module.main([])
    assert (fake_repo / "results" / "metrics.json").is_file()
    assert not (cwd / "results").exists()

    evaluate_module.main(["--output", "custom/metrics.json"])
    assert (cwd / "custom" / "metrics.json").is_file()
    assert not (fake_repo / "custom").exists()


def test_train_cli_anchors_defaults_and_passes_explicit_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)
    calls: list[list[str]] = []
    monkeypatch.setattr(train_module, "run_search", calls.append)
    monkeypatch.setattr(train_module, "write_training_npz", lambda path: Path(path))

    train_module.main([])
    args = calls[0]
    assert args[0] == str(fake_repo / "artifacts" / "train.npz")
    assert args[args.index("--outdir") + 1] == str(
        fake_repo / "artifacts" / "runs" / "own_train"
    )

    train_module.main(["--train-npz", "local/train.npz", "--outdir", "local/out"])
    args = calls[1]
    assert args[0] == str(Path("local/train.npz"))
    assert args[args.index("--outdir") + 1] == str(Path("local/out"))


def test_search_cli_default_outdir_anchors_to_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    data = tmp_path / "train.npz"
    np.savez(data, x=np.zeros((1, 57)), y=np.zeros(1, dtype=np.int64))
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)
    monkeypatch.setattr(
        search_module,
        "train",
        lambda x, y, trial, outdir: (0.0, b"a" * 57),
    )

    search_module.main([str(data), "--trials", "1"])

    outdir = fake_repo / "artifacts" / "runs" / "own_train"
    assert (outdir / "key.bin").read_bytes() == b"a" * 57
    assert (outdir / "trial0.bin").read_bytes() == b"a" * 57
    assert (outdir / "training_summary.json").is_file()
    assert not (cwd / "artifacts").exists()
