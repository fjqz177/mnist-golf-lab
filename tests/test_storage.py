from __future__ import annotations

from pathlib import Path

import numpy as np

from mnist_golf.storage import save_npy, save_npz


def _temporary_files(root: Path) -> list[str]:
    return [path.name for path in root.iterdir() if ".tmp" in path.name]


def test_save_npz_writes_exact_path_without_suffix(tmp_path: Path) -> None:
    array = np.arange(12, dtype=np.float64).reshape(3, 4)
    target = tmp_path / "archive"

    save_npz(target, a=array)

    assert target.is_file()
    assert not (tmp_path / "archive.npz").exists()
    with np.load(target, allow_pickle=False) as data:
        assert data.files == ["a"]
        assert np.array_equal(data["a"], array)
    assert _temporary_files(tmp_path) == []


def test_save_npz_creates_parent_directories_and_overwrites(
    tmp_path: Path,
) -> None:
    target = tmp_path / "missing" / "deeper" / "archive"
    first = np.array([1.0, 2.0], dtype=np.float64)
    second = np.array([[3, 4]], dtype=np.int64)

    save_npz(target, a=first)
    with np.load(target, allow_pickle=False) as data:
        assert np.array_equal(data["a"], first)

    target.write_bytes(b"stale contents")
    save_npz(target, compressed=True, b=second)

    with np.load(target, allow_pickle=False) as data:
        assert data.files == ["b"]
        assert np.array_equal(data["b"], second)
    assert not (target.parent / "archive.npz").exists()
    assert _temporary_files(target.parent) == []


def test_save_npy_writes_exact_path_without_suffix_and_overwrites(
    tmp_path: Path,
) -> None:
    target = tmp_path / "missing" / "preds"
    first = np.array([1, 2, 3], dtype=np.uint8)
    second = np.array([[4, 5], [6, 7]], dtype=np.int64)

    save_npy(target, first)
    assert target.is_file()
    assert not (target.parent / "preds.npy").exists()
    assert np.array_equal(np.load(target, allow_pickle=False), first)

    target.write_bytes(b"stale")
    save_npy(target, second)
    assert np.array_equal(np.load(target, allow_pickle=False), second)
    assert not (target.parent / "preds.npy").exists()
    assert _temporary_files(target.parent) == []
