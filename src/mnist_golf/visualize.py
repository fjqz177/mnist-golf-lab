"""Generate figures for the explanation and verification documents."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import load_mnist, repo_root
from .features import derivatives, extract_features_one, load_or_build_features
from .models import (
    KEY_154,
    byte_weight_matrix,
    predict_from_features,
)


def figure_dir() -> Path:
    path = repo_root() / "results" / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_weight_matrix(out: Path) -> None:
    key = KEY_154
    weights = byte_weight_matrix(key)
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    image = ax.imshow(weights / 2**63, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_yticks(range(10))
    ax.set_yticklabels([f"class {i}: $b^{{{11 + i}}}$" for i in range(10)])
    ax.set_xticks(range(0, 57, 3))
    ax.set_xticklabels(range(0, 57, 3))
    ax.set_xlabel("byte position j in the 57-byte key")
    ax.set_title(
        "154-byte model: signed int64 weight matrix W (10 x 57), normalized by $2^{63}$"
    )
    fig.colorbar(
        image, ax=ax, label="signed weight / $2^{63}$", fraction=0.025, pad=0.015
    )
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline(out: Path, image: np.ndarray) -> None:
    first, second = derivatives(image)
    product = image * second
    features = extract_features_one(image, "154")
    fig = plt.figure(figsize=(12, 7.4))
    grid = fig.add_gridspec(3, 8, height_ratios=[1, 1, 1.05], hspace=0.45, wspace=0.18)
    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(image, cmap="gray_r")
    ax.set_title("input X\n28 x 28", fontsize=9)
    ax.axis("off")
    labels = [
        ("a=0,k=0", "gx - gy"),
        ("a=0,k=1", "gx - gy"),
        ("a=1,k=0", "dxx"),
        ("a=1,k=1", "dxy"),
        ("a=2,k=0", "dxy"),
        ("a=2,k=1", "dyy"),
    ]
    for index, ((a, k), (code, math)) in enumerate(
        zip([(a, k) for a in range(3) for k in range(2)], labels)
    ):
        ax = fig.add_subplot(grid[0, 1 + index])
        vmax = np.percentile(np.abs(product[a, k]), 99.5) + 1e-9
        ax.imshow(product[a, k], cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(f"X * T[{a},{k}]\n{code}; {math}", fontsize=8)
        ax.axis("off")
    ax = fig.add_subplot(grid[1, 0:8])
    colors = ["#2864b4"] * 54 + ["#d55e00"] * 3
    ax.bar(np.arange(57), features, color=colors)
    ax.axvline(53.5, color="black", linestyle="--", linewidth=0.9)
    ax.set_xlim(-0.7, 56.7)
    ax.set_xlabel(
        "feature index: 0..53 are the 54 shared features; 54..56 are the three extra features used only by 154"
    )
    ax.set_ylabel("feature value")
    ax.set_title("57 selected outputs: transpose -> (n, i, k, a), flatten C-order")
    # Explain the exact flat order with a compact table.
    ax = fig.add_subplot(grid[2, :])
    ax.axis("off")
    text = (
        "Pipeline (one image):   X (28x28)\n"
        "   -> T = gradient(gradient(X)): (a=3, k=2, r=28, c=28)\n"
        "   -> Z = X * T:               (3, 2, 28, 28)\n"
        "   -> Y = irfftn(Z):           (3, 2, 28, 54)   [last axis 2*(28-1)=54]\n"
        "   -> Y.T:                     (n=54, i=28, k=2, a=3)\n"
        "   -> flat[:57] or [:3,:3].flat -> 57 / 54 features -> W f -> argmin"
    )
    ax.text(0.01, 0.5, text, family="monospace", fontsize=10, va="center")
    fig.suptitle(
        "A digit, its six derivative-product channels, and the 57 extracted features",
        y=0.99,
    )
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def plot_confusions(
    out: Path,
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> None:
    names = list(predictions)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, name in zip(axes.ravel(), names):
        matrix = confusion_matrix(y_test, predictions[name])
        ax.imshow(matrix, cmap="Blues")
        for i in range(10):
            for j in range(10):
                value = matrix[i, j]
                if value:
                    ax.text(
                        j,
                        i,
                        str(value),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value > matrix.max() * 0.55 else "black",
                    )
        accuracy = 100 * np.trace(matrix) / matrix.sum()
        ax.set_title(f"{name}: {accuracy:.2f}% test")
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
    fig.suptitle("Test-set confusion matrices (10,000 images each)", y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy(out: Path, metrics: dict) -> None:
    order = [
        ("cranmer_154", "154B Python release"),
        ("challenger_147", "147B Python release"),
        ("own_trained_154", "154B own training"),
        ("jelly_130", "130B Jelly (different language)"),
    ]
    rows = [
        (label, metrics["models"][key])
        for key, label in order
        if key in metrics["models"]
    ]
    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    train = [row.get("train_accuracy_percent") or 0 for _, row in rows]
    test = [row.get("test_accuracy_percent") or 0 for _, row in rows]
    ax.bar(x - width / 2, train, width, label="train (60,000)", color="#7fa6d6")
    ax.bar(x + width / 2, test, width, label="test (10,000)", color="#1f4e8c")
    for index, (_, row) in enumerate(rows):
        if row.get("train_accuracy_percent") is not None:
            ax.text(
                index - width / 2,
                train[index] + 0.15,
                f"{train[index]:.2f}%",
                ha="center",
                fontsize=8,
            )
        ax.text(
            index + width / 2,
            test[index] + 0.15,
            f"{test[index]:.2f}%",
            ha="center",
            fontsize=8,
        )
    ax.axhline(90, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([label for label, _ in rows], fontsize=8.5)
    ax.set_ylim(88, 100)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(
        "Verified accuracy: released models vs independent training (Jelly has no train eval here)"
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    outdir = figure_dir()
    x_train, y_train, x_test, y_test = load_mnist()
    metrics_path = repo_root() / "results" / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(
            "Run `uv run python -m mnist_golf.evaluate` before visualize.py"
        )
    import json

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    f154_tr, _, f154_te, _ = load_or_build_features(variant="154")
    f147_tr, _, f147_te, _ = load_or_build_features(variant="147")

    # Pick an image that is correctly classified by both released programs.
    key154 = byte_weight_matrix(KEY_154)
    from .models import KEY_147

    predictions = {
        "cranmer_154": predict_from_features(f154_te, key154),
        "challenger_147": predict_from_features(f147_te, byte_weight_matrix(KEY_147)),
        "jelly_130": np.load(
            repo_root() / "results" / "jelly_130_predictions.npy"
        ).astype(np.int64),
    }
    own_key_path = repo_root() / "artifacts" / "own_train" / "key.bin"
    if own_key_path.exists():
        predictions["own_trained_154"] = predict_from_features(
            f154_te, byte_weight_matrix(own_key_path.read_bytes())
        )
    plot_weight_matrix(outdir / "weights_154.png")
    plot_pipeline(outdir / "pipeline_154.png", x_test[0])
    plot_confusions(outdir / "confusion_matrices.png", y_test, predictions)
    plot_accuracy(outdir / "accuracy_summary.png", metrics)
    print(f"wrote figures to {outdir}")


if __name__ == "__main__":
    main()
