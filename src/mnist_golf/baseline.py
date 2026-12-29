"""Unconstrained readout ceiling for the fixed 57-feature representation.

Requires the optional ``search`` dependency group (scikit-learn):
    uv sync --all-extras
    uv run python -m mnist_golf.baseline
"""

from __future__ import annotations

import json

from .features import load_or_build_features
from .paths import default_baseline_result_path


def main() -> None:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    f_train, y_train, f_test, y_test = load_or_build_features(variant="154")
    scaler = StandardScaler().fit(f_train)
    a = scaler.transform(f_train)
    b = scaler.transform(f_test)
    model = LogisticRegression(alpha=0.1, max_iter=300).fit(a, y_train)
    result = {
        "note": "Unconstrained multinomial logistic readout on the 57 features; not byte-constrained.",
        "features": 57,
        "preprocessing": "StandardScaler fitted on the 60,000 training images",
        "model": "sklearn.linear_model.LogisticRegression(alpha=0.1, max_iter=300)",
        "train_correct": int(np.sum(model.predict(a) == y_train)),
        "train_total": int(len(y_train)),
        "test_correct": int(np.sum(model.predict(b) == y_test)),
        "test_total": int(len(y_test)),
        "test_accuracy_percent": round(float(model.score(b, y_test) * 100), 4),
    }
    path = default_baseline_result_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
