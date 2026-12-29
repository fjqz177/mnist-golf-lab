"""Small reproducible screening of pointwise pixel x derivative formulas.

This is NOT PySR or Astra: it evaluates a fixed family of candidate formulas
with a low-frequency cosine bank and a linear readout on a 3,000/2,000 split
of the first 5,000 training images. It demonstrates why the family
``second_derivative * gradient_or_pixel`` is a plausible symbolic-search
outcome. No test images are used.

Requires scikit-learn (optional ``search`` group):
    uv run python -m mnist_golf.formula_screen
"""

from __future__ import annotations

import json

import numpy as np

from .data import load_train_mnist
from .paths import default_formula_screen_result_path


def build_candidates(x: np.ndarray) -> dict[str, np.ndarray]:
    gy, gx = np.gradient(x, axis=(1, 2))
    hyy, hxy = np.gradient(gy, axis=(1, 2))
    hyx, hxx = np.gradient(gx, axis=(1, 2))
    hxy = (hxy + hyx) / 2
    return {
        "x": x,
        "gx": gx,
        "gy": gy,
        "gxx": hxx,
        "gxy": hxy,
        "gyy": hyy,
        "x*gx": x * gx,
        "x*gy": x * gy,
        "x*gxx": x * hxx,
        "x*gxy": x * hxy,
        "x*gyy": x * hyy,
        "x*(gxx+gyy)": x * (hxx + hyy),
        "x*(gxx+gxy+gyy)": x * (hxx + hxy + hyy),
        "gx*gxx": gx * hxx,
        "gx*gxy": gx * hxy,
        "gx*gyy": gx * hyy,
        "gy*gxx": gy * hxx,
        "gy*gxy": gy * hxy,
        "gy*gyy": gy * hyy,
        "gx^2+gy^2": gx * gx + gy * gy,
        "gxx^2+gyy^2": hxx * hxx + hyy * hyy,
        "gx*gxy+gy*gyy": gx * hxy + gy * hyy,
        "x+gxx": x + hxx,
        "x+gx": x + gx,
    }


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x_train, y_train = load_train_mnist()
    x = x_train[:5000].astype(np.float64)
    y = y_train[:5000].astype(int)
    candidates = build_candidates(x)

    coords = np.arange(28)
    basis = []
    for u in range(5):
        for v in range(5):
            basis.append(
                np.outer(
                    np.cos(np.pi * u * (coords + 0.5) / 28),
                    np.cos(np.pi * v * (coords + 0.5) / 28),
                )
            )
    bank = np.stack(basis).reshape(25, 784)

    rows = []
    for name, pointwise in candidates.items():
        projected = pointwise.reshape(len(pointwise), -1) @ bank.T
        scaler = StandardScaler().fit(projected[:3000])
        fit = scaler.transform(projected[:3000])
        val = scaler.transform(projected[3000:])
        classifier = LogisticRegression(alpha=1.0, max_iter=300).fit(fit, y[:3000])
        accuracy = float((classifier.predict(val) == y[3000:]).mean() * 100)
        rows.append(
            {"formula": name, "validation_accuracy_percent": round(accuracy, 2)}
        )
    rows.sort(key=lambda row: row["validation_accuracy_percent"], reverse=True)
    result = {
        "note": (
            "Fixed candidate screening, not PySR/Astra reproduction. "
            "First 5,000 training images only; fit 0..2999, validate 3000..4999; "
            "test split untouched. 25 low-frequency cosines (u,v=0..4), "
            "StandardScaler + LogisticRegression(alpha=1.0)."
        ),
        "candidates": rows,
    }
    path = default_formula_screen_result_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Top 8 formulas:")
    for row in rows[:8]:
        print(f"  {row['validation_accuracy_percent']:5.2f}%  {row['formula']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
