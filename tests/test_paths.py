from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

import mnist_golf.data as data_module
import mnist_golf.evaluate as evaluate_module
import mnist_golf.independent_search.prepare as prepare_module
import mnist_golf.independent_search.search as search_module
import mnist_golf.paths as paths_module
import mnist_golf.train as train_module
from mnist_golf.evaluate import _find_trained_key, _read_trained_key, evaluate
from mnist_golf.paths import resolve_cli_path


def test_data_reexports_repo_root_from_paths() -> None:
    assert data_module.repo_root is paths_module.repo_root


def test_resolve_cli_path_uses_repo_root_for_omitted_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert resolve_cli_path(None, paths_module.default_metrics_path()) == (
        paths_module.repo_root() / "results" / "metrics.json"
    )


def test_explicit_output_path_stays_relative_to_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    path = resolve_cli_path("out/metrics.json", paths_module.default_metrics_path())

    assert path == Path("out/metrics.json")
    assert path.resolve() == tmp_path / "out" / "metrics.json"


def test_committed_path_helpers_anchor_to_fake_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)

    assert paths_module.results_dir() == fake_repo / "results"
    assert paths_module.default_metrics_path() == fake_repo / "results" / "metrics.json"
    assert paths_module.default_jelly_predictions_path() == (
        fake_repo / "results" / "jelly_130_predictions.npy"
    )
    assert paths_module.default_figures_dir() == fake_repo / "results" / "figures"
    assert paths_module.default_trained_key_path() == (
        fake_repo / "results" / "own_train" / "key.bin"
    )
    assert paths_module.default_baseline_result_path() == (
        fake_repo / "results" / "baseline_linear.json"
    )
    assert paths_module.default_formula_screen_result_path() == (
        fake_repo / "results" / "formula_screening.json"
    )
    assert paths_module.default_relaxation_result_path() == (
        fake_repo / "results" / "relaxation_demo.json"
    )


def test_local_path_helpers_anchor_to_fake_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)

    assert paths_module.local_dir() == fake_repo / "local"
    assert paths_module.default_data_dir() == fake_repo / "local" / "data" / "raw"
    assert paths_module.default_cache_dir() == fake_repo / "local" / "cache"
    assert paths_module.default_feature_cache_path("154") == (
        fake_repo / "local" / "cache" / "features_mnist_154.npz"
    )
    assert paths_module.default_feature_cache_path("147") == (
        fake_repo / "local" / "cache" / "features_mnist_147.npz"
    )
    assert paths_module.default_train_feature_cache_path("154") == (
        fake_repo / "local" / "cache" / "features_mnist_154_train.npz"
    )
    assert paths_module.default_train_feature_cache_path("147") == (
        fake_repo / "local" / "cache" / "features_mnist_147_train.npz"
    )
    assert paths_module.default_train_npz_path() == (
        fake_repo / "local" / "cache" / "train.npz"
    )
    assert paths_module.default_own_train_dir() == (
        fake_repo / "local" / "runs" / "own_train"
    )
    local_helpers = [
        paths_module.default_data_dir,
        paths_module.default_cache_dir,
        paths_module.default_feature_cache_path,
        paths_module.default_train_feature_cache_path,
        paths_module.default_train_npz_path,
        paths_module.default_own_train_dir,
    ]
    for helper in local_helpers:
        assert helper().is_relative_to(fake_repo / "local")


def test_pytest_and_ruff_caches_are_configured_under_local_cache() -> None:
    with (paths_module.repo_root() / "pyproject.toml").open("rb") as handle:
        config = tomllib.load(handle)

    pytest_cache = config["tool"]["pytest"]["ini_options"]["cache_dir"]
    ruff_cache = config["tool"]["ruff"]["cache-dir"]

    assert pytest_cache == "local/cache/pytest"
    assert ruff_cache == "local/cache/ruff"
    assert Path(pytest_cache).is_relative_to("local/cache")
    assert Path(ruff_cache).is_relative_to("local/cache")


def test_prepare_main_anchors_default_train_npz_to_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)
    captured: list[Path] = []

    def fake_write_training_npz(path: str | Path) -> Path:
        captured.append(Path(path))
        return Path(path)

    monkeypatch.setattr(prepare_module, "write_training_npz", fake_write_training_npz)

    result = prepare_module.main()

    expected = fake_repo / "local" / "cache" / "train.npz"
    assert captured == [expected]
    assert result == expected
    assert not (cwd / "local").exists()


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


@pytest.mark.parametrize("payload", [b'"' * 57, b"\\" * 57])
def test_read_trained_key_rejects_bytes_outside_codebook(
    tmp_path: Path, payload: bytes
) -> None:
    path = tmp_path / "bad-codebook.bin"
    path.write_bytes(payload)

    with pytest.raises(ValueError, match="93-byte printable ASCII codebook"):
        _read_trained_key(path)


def test_default_trained_key_must_exist_and_uses_fake_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    monkeypatch.setattr(paths_module, "repo_root", lambda: fake_repo)

    with pytest.raises(FileNotFoundError, match="Trained key not found"):
        _find_trained_key(None)

    key_path = fake_repo / "results" / "own_train" / "key.bin"
    key_path.parent.mkdir(parents=True)
    key_path.write_bytes(b"a" * 57)
    assert _find_trained_key(None) == key_path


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
    assert args[0] == str(fake_repo / "local" / "cache" / "train.npz")
    assert args[args.index("--outdir") + 1] == str(
        fake_repo / "local" / "runs" / "own_train"
    )

    train_module.main(["--train-npz", "custom/train.npz", "--outdir", "custom/out"])
    args = calls[1]
    assert args[0] == str(Path("custom/train.npz"))
    assert args[args.index("--outdir") + 1] == str(Path("custom/out"))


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

    outdir = fake_repo / "local" / "runs" / "own_train"
    assert (outdir / "key.bin").read_bytes() == b"a" * 57
    assert (outdir / "trial0.bin").read_bytes() == b"a" * 57
    assert (outdir / "training_summary.json").is_file()
    assert not (cwd / "local").exists()
