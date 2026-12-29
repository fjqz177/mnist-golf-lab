"""Pedagogical continuous relaxation followed by discrete coordinate descent.

This is an intentionally simple baseline, not the main trainer. Each byte
position has a softmax distribution over the 93 allowed bytes; the expected
weight matrix is differentiable. Adam optimises the mixture, the distribution
is hardened to one byte per position, and single-byte coordinate descent on
training cross-entropy polishes the discrete key. The test split is touched
only once, after all training and selection are finished.
"""

from __future__ import annotations

import json
import time

import numpy as np

from .features import load_or_build_features
from .models import POWERS, TRAINABLE_BYTES
from .paths import default_relaxation_result_path


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def main() -> None:
    f_train, y_train, f_test, y_test = load_or_build_features(variant="154")
    rms = float(np.sqrt((f_train**2).mean()))
    features = f_train / rms
    test_features = f_test / rms
    base = TRAINABLE_BYTES.astype(np.int64)
    code = (base[None, :] ** POWERS[:, None]).T.astype(np.float64) / 2**63  # 93 x 10
    one_hot = np.eye(10, dtype=np.float64)[y_train]
    n = len(features)
    rng = np.random.default_rng(42)
    logits = rng.normal(0, 1.0, (57, len(code)))
    start = time.time()

    def adam_phase(latent, temperature, steps, lr, beta, label):
        m = np.zeros_like(latent)
        v = np.zeros_like(latent)
        for step in range(1, steps + 1):
            probs = softmax(latent / temperature, axis=1)
            weights = probs @ code  # 57 x 10
            z = -beta * (features @ weights)
            pred_prob = softmax(z, axis=1)
            loss = -float(np.log(pred_prob[np.arange(n), y_train] + 1e-30).mean())
            d_z = (pred_prob - one_hot) / n
            d_w = -beta * (features.T @ d_z)
            d_probs = d_w @ code.T
            d_latent = (
                probs
                * (d_probs - (d_probs * probs).sum(1, keepdims=True))
                / temperature
            )
            m = 0.9 * m + 0.1 * d_latent
            v = 0.999 * v + 0.001 * d_latent * d_latent
            m_hat = m / (1 - 0.9**step)
            v_hat = v / (1 - 0.999**step)
            latent = latent - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        train_acc = float((np.argmin(features @ weights, 1) == y_train).mean() * 100)
        print(
            f"[{time.time() - start:6.1f}s] {label:10s} loss={loss:.4f} train_acc={train_acc:.2f}%",
            flush=True,
        )
        return latent, train_acc

    phases = [
        (1.0, 200, 0.05, 0.3, "phase-1.0"),
        (0.5, 150, 0.05, 0.3, "phase-0.5"),
        (0.25, 150, 0.03, 0.3, "phase-0.25"),
        (0.1, 100, 0.02, 0.3, "phase-0.1"),
        (0.04, 100, 0.01, 0.3, "phase-0.04"),
    ]
    continuous_train = 0.0
    for temperature, steps, lr, beta, label in phases:
        logits, continuous_train = adam_phase(
            logits, temperature, steps, lr, beta, label
        )

    chosen = np.argmax(softmax(logits / 0.04, axis=1), axis=1)
    weights = code[chosen]  # 57 x 10
    discrete_train = float((np.argmin(features @ weights, 1) == y_train).mean() * 100)
    print(f"after discretization: train_acc={discrete_train:.2f}%", flush=True)

    # Single-byte coordinate descent on training cross-entropy, using the first
    # 20,000 training images as a deterministic subset.
    subset = np.arange(20000)
    sub_f = features[subset]
    sub_y = y_train[subset]
    beta = 0.3
    chosen_indices = np.array(
        [np.flatnonzero(base == b)[0] for b in base[chosen]], dtype=int
    )
    # These are the negative scores, used as logits for cross-entropy.
    total_loss = -beta * (sub_f @ code[chosen_indices])
    n_bytes = len(base)
    m_sub = len(sub_y)
    sweeps_done = 0
    for sweep in range(6):
        changed = 0
        order = np.random.default_rng(sweep).permutation(57)
        for j in order:
            delta = code - code[chosen_indices[j]]
            cand = (
                total_loss[:, None, :]
                - (beta * sub_f[:, j])[:, None, None] * delta[None, :, :]
            )
            mx = cand.max(2, keepdims=True)
            lse = np.log(np.exp(cand - mx).sum(2)) + mx[:, :, 0]
            losses = (
                lse
                - cand[
                    np.arange(m_sub)[:, None],
                    np.arange(n_bytes)[None, :],
                    sub_y[:, None],
                ]
            ).mean(0)
            best = int(np.argmin(losses))
            if (
                best != chosen_indices[j]
                and losses[best] < losses[chosen_indices[j]] - 1e-7
            ):
                total_loss = (
                    total_loss
                    - (beta * sub_f[:, j])[:, None]
                    * (code[best] - code[chosen_indices[j]])[None, :]
                )
                chosen_indices[j] = best
                changed += 1
        sweeps_done = sweep + 1
        print(
            f"[{time.time() - start:6.1f}s] coordinate sweep {sweep + 1}: changed={changed}",
            flush=True,
        )
        if changed == 0:
            break

    final_weights = code[chosen_indices]
    final_train = float(
        (np.argmin(features @ final_weights, 1) == y_train).mean() * 100
    )
    # Test split is evaluated exactly once, after every training decision.
    final_test = float(
        (np.argmin(test_features @ final_weights, 1) == y_test).mean() * 100
    )
    key = bytes(base[chosen_indices].astype(np.uint8).tolist())
    result = {
        "note": (
            "Pedagogical baseline: softmax mixture over byte choices -> Adam -> "
            "argmax hardening -> single-byte coordinate descent on the first "
            "20,000 training images. This is NOT the main discrete-search trainer."
        ),
        "continuous_mixture_train_accuracy_percent": round(continuous_train, 4),
        "after_hardening_train_accuracy_percent": round(discrete_train, 4),
        "after_coordinate_descent_train_accuracy_percent": round(final_train, 4),
        "final_test_accuracy_percent": round(final_test, 4),
        "coordinate_sweeps": sweeps_done,
        "key_utf8": key.decode("ascii"),
        "key_bytes": len(key),
    }
    path = default_relaxation_result_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"elapsed: {time.time() - start:.1f}s")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
