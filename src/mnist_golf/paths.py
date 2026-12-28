"""Repository-root defaults and explicit CLI path resolution."""

from __future__ import annotations

from pathlib import Path

from .data import repo_root


def repo_path(*parts: str) -> Path:
    """Return a path rooted at the checkout, independent of the working directory."""
    return repo_root().joinpath(*parts)


def default_output_path(value: str | Path | None, *default_parts: str) -> Path:
    """Anchor defaults at the repository root; keep explicit paths relative to cwd."""
    if value is None:
        return repo_path(*default_parts)
    return Path(value)
