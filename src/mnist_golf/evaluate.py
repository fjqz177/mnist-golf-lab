"""Reproduce all reported metrics and write a machine-readable results file.

Usage:
    uv run python -m mnist_golf.evaluate --output results/metrics.json
    uv run python -m mnist_golf.evaluate --jelly run --output results/metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

from .data import MNIST_FILES, default_data_dir, load_mnist, repo_root
from .features import load_or_build_features
from .jelly import describe as describe_jelly, predict_many
from .models import (
    CODE_147,
    CODE_154,
    KEY_147,
    KEY_154,
    byte_weight_matrix,
    describe_sizes,
    predict_from_features,
    run_published_snippet,
)
from .paths import resolve_cli_path


def _accuracy(pred: np.ndarray, y: np.ndarray) -> tuple[int, int, float]:
    correct = int(np.sum(pred == y))
    total = int(len(y))
    return correct, total, round(100.0 * correct / total, 4)


def _sha256_text(text: str, encoding: str = "utf-8") -> str:
    return hashlib.sha256(text.encode(encoding)).hexdigest()


def _find_trained_key(explicit: str | Path | None) -> Path | None:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Trained key not found: {path}")
        return path
    candidate = resolve_cli_path(None, "artifacts", "own_train", "key.bin")
    return candidate if candidate.is_file() else None


def _read_trained_key(path: Path) -> bytes:
    key = path.read_bytes()
    if len(key) != 57:
        raise ValueError(f"Trained key at {path} must be 57 bytes, got {len(key)}")
    return key


def evaluate(
    *,
    jelly_mode: str = "auto",
    jelly_cache: str | Path | None = None,
    trained_key: str | Path | None = None,
    jelly_progress: int = 1000,
) -> dict:
    trained = _find_trained_key(trained_key)
    trained_bytes = _read_trained_key(trained) if trained is not None else None

    x_train, y_train, x_test, y_test = load_mnist(default_data_dir())
    f154_tr, y_train_154, f154_te, y_test_154 = load_or_build_features(variant="154")
    f147_tr, _, f147_te, _ = load_or_build_features(variant="147")
    assert np.array_equal(y_train_154, y_train) and np.array_equal(y_test_154, y_test)

    sizes = describe_sizes()
    metrics: dict = {
        "dataset": {
            "name": "MNIST (official IDX)",
            "train_images": len(x_train),
            "test_images": len(x_test),
            "files": MNIST_FILES,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "numpy_default_signed_int_bits": int(np.arange(3).dtype.itemsize * 8),
            "numpy_int64_arithmetic": bool(
                np.array_equal(
                    np.array([64], dtype=np.int64) ** 11, np.array([0], dtype=np.int64)
                )
            ),
        },
        "models": {},
    }

    for name, key, code, f_tr, f_te, variant, url in [
        (
            "cranmer_154",
            KEY_154,
            CODE_154,
            f154_tr,
            f154_te,
            "154",
            "https://x.com/MilesCranmer/status/2137236204248764563",
        ),
        (
            "challenger_147",
            KEY_147,
            CODE_147,
            f147_tr,
            f147_te,
            "147",
            "https://x.com/SolsticeEm73365/status/2137307196853739661",
        ),
    ]:
        weights = byte_weight_matrix(key)
        p_train = predict_from_features(f_tr, weights)
        p_test = predict_from_features(f_te, weights)
        tr_c, tr_n, tr_acc = _accuracy(p_train, y_train)
        te_c, te_n, te_acc = _accuracy(p_test, y_test)
        # Verify the vectorized implementation against literal execution of the
        # published snippet on a deterministic subset of test images.
        snippet_matches = [
            run_published_snippet(code, x_test[i]) == int(p_test[i]) for i in range(25)
        ]
        assert all(snippet_matches), f"Snippet mismatch for {name}"
        metrics["models"][name] = {
            "label": "Miles Cranmer 154-byte classifier"
            if name == "cranmer_154"
            else "aiusecaneverything 147-byte classifier",
            "language": "Python + NumPy",
            "source_url": url,
            "source_note": (
                "Published X text displays an extra line break after '@'; the canonical "
                "3-line program joins '@' directly with 'fft.irfftn' and is exactly 154 bytes."
                if variant == "154"
                else "Published X text displays an extra line break after '@'; the canonical "
                "3-line program is exactly 147 bytes. Uses 54 features and a 54-byte key."
            ),
            "program_bytes": sizes[variant]["program_bytes"],
            "program_chars": sizes[variant]["program_chars"],
            "program_lines": sizes[variant]["lines"],
            "key_bytes": len(key),
            "dense_weights": {
                "shape": list(weights.shape),
                "dtype": str(weights.dtype),
                "raw_int64_bytes": int(weights.size * 8),
            },
            "train_correct": tr_c,
            "train_total": tr_n,
            "train_accuracy_percent": tr_acc,
            "test_correct": te_c,
            "test_total": te_n,
            "test_accuracy_percent": te_acc,
            "key_utf8": key.decode("ascii"),
            "code_sha256": _sha256_text(code, "ascii"),
            "key_sha256": hashlib.sha256(key).hexdigest(),
        }

    # 130-byte Jelly-code-page program.
    jelly_info = describe_jelly()
    cache = resolve_cli_path(jelly_cache, "results", "jelly_130_predictions.npy")
    if jelly_mode == "skip":
        pass
    else:
        if jelly_mode == "run" or not cache.exists():
            print("Running the Jelly program over 10,000 test images...")
            preds = predict_many(x_test, progress=jelly_progress)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, preds.astype(np.int16))
        else:
            preds = np.load(cache).astype(np.int16)
        if len(preds) != len(y_test):
            raise ValueError("Jelly prediction cache has the wrong length")
        te_c, te_n, te_acc = _accuracy(preds, y_test)
        metrics["models"]["jelly_130"] = {
            "label": "aiusecaneverything 130-byte Jelly-code-page classifier",
            "language": "Jelly code page (not Python)",
            "source_url": jelly_info["source_url"],
            "program_bytes": jelly_info["jelly_codepage_bytes"],
            "program_chars": jelly_info["jelly_chars"],
            "utf8_bytes": jelly_info["utf8_bytes"],
            "program_codepage_bytes": jelly_info["jelly_codepage_bytes"],
            "test_correct": te_c,
            "test_total": te_n,
            "test_accuracy_percent": te_acc,
            "train_accuracy_percent": None,
            "jelly_program": jelly_info,
            "source_note": (
                "A Jelly program published in Jelly code-page symbols. 130 is its "
                "Jelly-code-page size; the tweet text is 242 UTF-8 bytes. Per the "
                "author's replies it uses deskewed gradient/projection features, no "
                "imports, and sin(c^m) weight generation from a 64-byte key, not the "
                "154/147-byte NumPy integer-overflow algorithm."
            ),
            "test_predictions_sha256": hashlib.sha256(
                preds.astype(np.int16).tobytes()
            ).hexdigest(),
        }

    if trained is not None:
        assert trained_bytes is not None
        key = trained_bytes
        w = byte_weight_matrix(key)
        p_train = predict_from_features(f154_tr, w)
        p_test = predict_from_features(f154_te, w)
        tr_c, tr_n, tr_acc = _accuracy(p_train, y_train)
        te_c, te_n, te_acc = _accuracy(p_test, y_test)
        metrics["models"]["own_trained_154"] = {
            "label": "Independent 57-byte search (this repository)",
            "language": "Python + NumPy (same fixed feature map and codebook)",
            "program_bytes": 154,
            "key_bytes": 57,
            "train_correct": tr_c,
            "train_total": tr_n,
            "train_accuracy_percent": tr_acc,
            "test_correct": te_c,
            "test_total": te_n,
            "test_accuracy_percent": te_acc,
            "key_utf8": key.decode("ascii"),
            "key_path": str(trained.relative_to(repo_root()))
            if trained.is_relative_to(repo_root())
            else str(trained),
            "source_note": (
                "Trained from scratch on the 60,000 training images using the "
                "independent MIT-adapted discrete search. Test split is used only "
                "for this evaluation. It does not reproduce Cranmer's original weights."
            ),
        }

    metrics["comparability_notes"] = [
        "154 and 147 are ASCII Python+NumPy programs with identical feature family; 147 uses 54 features and 54 bytes of weights.",
        "130 is a Jelly code-page program, not UTF-8 Python source: 130 code-page bytes vs 242 UTF-8 bytes; its algorithm differs from Cranmer's byte-power classifier.",
        "Exact original metrics are reproduced from released programs/weights; the original Astra+PySR training script was not published.",
        "The independent trainer reproduces the architecture with its own weights; its accuracy need not equal the original released key.",
        "Model selection is done on the training split when supported; the Jelly author reports the same rule, though no Jelly training code is public.",
    ]
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None, help="default: results/metrics.json")
    parser.add_argument("--jelly", choices=["auto", "run", "skip"], default="auto")
    parser.add_argument(
        "--jelly-cache",
        default=None,
        help="default: results/jelly_130_predictions.npy",
    )
    parser.add_argument("--trained-key", default=None)
    parser.add_argument("--jelly-progress", type=int, default=1000)
    args = parser.parse_args(argv)
    metrics = evaluate(
        jelly_mode=args.jelly,
        jelly_cache=args.jelly_cache,
        trained_key=args.trained_key,
        jelly_progress=args.jelly_progress,
    )
    out = resolve_cli_path(args.output, "results", "metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    for name, item in metrics["models"].items():
        print(
            f"{name:20s} bytes={item.get('program_bytes')} "
            f"test={item.get('test_accuracy_percent')}% "
            f"({item.get('test_correct')}/{item.get('test_total')})"
        )


if __name__ == "__main__":
    main()
