"""Exact 154- and 147-byte programs, weights, and NumPy inference."""

from __future__ import annotations

import numpy as np

from .features import extract_features_batch, validate_image

# Canonical three-line forms. Joining "@" with "fft.irfftn" is semantically
# identical to the line-wrapped form displayed by X, and is exactly 154/147
# ASCII bytes. (The displayed X text contains one extra newline.)
KEY_154 = b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"
KEY_147 = b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"

CODE_154 = (
    "from numpy import*\n"
    "d=gradient\n"
    'p=argmin([*b"' + KEY_154.decode("ascii") + '"]**c_[11:21]@'
    "fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])"
)

CODE_147 = (
    "from numpy import*\n"
    "d=gradient\n"
    'p=argmin([*b"' + KEY_147.decode("ascii") + '"]**c_[11:21]@'
    "fft.irfftn(X*d(d(X))).T[:3,:3].flat)"
)

# Byte values used by the discrete search: printable ASCII minus quote and
# backslash, since either cannot appear unescaped inside the byte literal.
TRAINABLE_BYTES = np.array(
    [b for b in range(32, 127) if chr(b) not in '"\\'], dtype=np.uint8
)
_ALLOWED_KEY_VALUES = frozenset(int(value) for value in TRAINABLE_BYTES)

POWERS = np.arange(11, 21, dtype=np.int64)


def validate_key_bytes(key: bytes) -> bytes:
    """Validate a 57-byte key from the 93-byte printable ASCII codebook."""
    if len(key) != 57:
        raise ValueError(f"Trained key must be 57 bytes, got {len(key)}")
    if any(value not in _ALLOWED_KEY_VALUES for value in key):
        raise ValueError(
            "Trained key must use only the 93-byte printable ASCII codebook"
        )
    return key


def byte_weight_matrix(key: bytes | str) -> np.ndarray:
    """Map N bytes to the 10 x N signed int64 weight matrix.

    NumPy int64 arithmetic wraps modulo 2**64. The bit pattern is interpreted
    as a signed two's-complement integer. Row ``c`` contains the weights for
    class ``c``; entry ``(c, j)`` is ``key[j] ** (11 + c)``.
    """
    if isinstance(key, str):
        key = key.encode("ascii")
    base = np.frombuffer(key, dtype=np.uint8).astype(np.int64)
    return np.asarray(base[None, :] ** POWERS[:, None], dtype=np.int64)


def scores_from_features(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the ten class scores (lower wins) for each feature row.

    ``features`` has shape (N, 57) and ``weights`` has shape (10, 57).
    """
    return np.asarray(features, dtype=np.float64) @ np.asarray(weights).T


def predict_from_features(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Predict digits by taking argmin over the ten class scores."""
    return np.argmin(scores_from_features(features, weights), axis=1).astype(np.int64)


def predict_154(images: np.ndarray) -> np.ndarray:
    return predict_from_features(
        extract_features_batch(images), byte_weight_matrix(KEY_154)
    )


def predict_147(images: np.ndarray) -> np.ndarray:
    return predict_from_features(
        extract_features_batch(images, "147"), byte_weight_matrix(KEY_147)
    )


def run_published_snippet(code: str, image: np.ndarray) -> int:
    """Execute a published snippet verbatim on one 28x28 image."""
    namespace: dict[str, object] = {"X": validate_image(image)}
    exec(code, namespace)
    return int(namespace["p"])


def describe_sizes() -> dict[str, dict[str, int | str]]:
    """Return byte counts and the count without the canonical newlines."""
    rows: dict[str, dict[str, int | str]] = {}
    for name, code, key in [
        ("154", CODE_154, KEY_154),
        ("147", CODE_147, KEY_147),
    ]:
        rows[name] = {
            "program_bytes": len(code.encode("ascii")),
            "program_chars": len(code),
            "key_bytes": len(key),
            "lines": len(code.splitlines()),
        }
    return rows


if __name__ == "__main__":
    for name, info in describe_sizes().items():
        print(name, info)
    print("154-byte weight shape (classes x bytes):", byte_weight_matrix(KEY_154).shape)
