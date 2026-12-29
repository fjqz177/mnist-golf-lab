"""Repository-root defaults and explicit CLI path resolution.

This module is the single source of truth for default input/output locations.
Committed results live under ``results/``; local-only generated files live under
``local/`` (ignored by Git, see README).
"""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the directory containing pyproject.toml."""
    return Path(__file__).resolve().parents[2]


def repo_path(*parts: str) -> Path:
    """Return a path rooted at the checkout, independent of the working directory."""
    return repo_root().joinpath(*parts)


# Committed results and audit evidence.
def results_dir() -> Path:
    return repo_path("results")


def default_metrics_path() -> Path:
    return results_dir() / "metrics.json"


def default_jelly_predictions_path() -> Path:
    return results_dir() / "jelly_130_predictions.npy"


def default_figures_dir() -> Path:
    return results_dir() / "figures"


def default_trained_key_path() -> Path:
    return results_dir() / "own_train" / "key.bin"


def default_baseline_result_path() -> Path:
    return results_dir() / "baseline_linear.json"


def default_formula_screen_result_path() -> Path:
    return results_dir() / "formula_screening.json"


def default_relaxation_result_path() -> Path:
    return results_dir() / "relaxation_demo.json"


# Local-only workspace (ignored by Git).
def local_dir() -> Path:
    return repo_path("local")


def default_data_dir() -> Path:
    """Official MNIST IDX files downloaded by ``python -m mnist_golf.data``."""
    return local_dir() / "data" / "raw"


def default_cache_dir() -> Path:
    return local_dir() / "cache"


def default_feature_cache_path(variant: str = "154") -> Path:
    return default_cache_dir() / f"features_mnist_{variant}.npz"


def default_train_feature_cache_path(variant: str = "154") -> Path:
    return default_cache_dir() / f"features_mnist_{variant}_train.npz"


def default_train_npz_path() -> Path:
    return default_cache_dir() / "train.npz"


def default_own_train_dir() -> Path:
    return local_dir() / "runs" / "own_train"


def resolve_cli_path(value: str | Path | None, default: str | Path) -> Path:
    """Anchor omitted paths at the repo root; keep explicit paths relative to cwd."""
    if value is None:
        default_path = Path(default)
        if default_path.is_absolute():
            return default_path
        return repo_path(str(default_path))
    return Path(value)
