"""Verified runner for the 130-character Jelly-code-page MNIST program.

This is NOT the numpy byte-power program. The challenger published a Jelly
program using deskewed gradient/projection features and sin-generated weights.
It occupies 130 Jelly-code-page bytes (242 bytes if the tweet text is stored as
UTF-8). The Jelly interpreter is vendored under ``_jelly`` (MIT license).
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from .features import validate_image, validate_image_batch

with warnings.catch_warnings():
    # The upstream Jelly interpreter contains a few regex/escape literals that
    # trigger SyntaxWarning on Python 3.12+. It is vendored unmodified.
    warnings.simplefilter("ignore", SyntaxWarning)
    from ._jelly import interpreter as ji

# Exact final line of https://x.com/SolsticeEm73365/status/2137352725448818863
JELLY_130 = '14ŒR÷3¶ḋ¢ḋ¢×¢:FS$ṙ"@µ,ZḊI+2\\€Ɗ€Z€2¦ŒċP€ḋþ⁹×þ5÷⁵ÆSƊ¤$⁺F¶“ƒḃ{z,V@zZẏSḌƈṗ`1]%ṀƥWṡạÇṁṙżẇ(|+Ƥẇ=Ạ2°ȷÐ|Ỵ)ṙ;tⱮÆtẋpṇtÑṗƤȮṂy÷ƲçÞ]2‘*þ⁵ÆSḋÇM’'

# Exact 147-byte Python program from
# https://x.com/SolsticeEm73365/status/2137307196853739661
_TWEET_130_URL = "https://x.com/SolsticeEm73365/status/2137352725448818863"


def decode_jelly_bytes(text: str = JELLY_130) -> bytes:
    """Convert Jelly code-page symbols to their one-byte opcode values."""
    missing = [char for char in text if char not in ji.code_page]
    if missing:
        raise ValueError(f"Characters outside Jelly code page: {missing!r}")
    return bytes(ji.code_page.index(char) for char in text)


def _validated_image(image: np.ndarray) -> np.ndarray:
    image = validate_image(image)
    if int(image.min()) == int(image.max()):
        raise ValueError("Jelly program requires a non-constant 28x28 image")
    return image


def validate_predictions(
    predictions: np.ndarray, *, expected_length: int
) -> np.ndarray:
    """Validate cached Jelly predictions and return them as int16."""
    preds = np.asarray(predictions)
    if preds.shape != (expected_length,):
        raise ValueError(
            f"Jelly predictions must have shape ({expected_length},), got {preds.shape}"
        )
    if not np.issubdtype(preds.dtype, np.integer):
        raise ValueError(f"Jelly predictions must be integers, got dtype {preds.dtype}")
    if expected_length and (int(preds.min()) < 0 or int(preds.max()) > 9):
        raise ValueError("Jelly predictions must be digits in 0..9")
    return preds.astype(np.int16)


def verify_prediction_sample(
    predictions: np.ndarray, images: np.ndarray, *, count: int = 8
) -> None:
    """Spot-check cached predictions against the current program and input data."""
    sample_size = min(count, len(predictions), len(images))
    if sample_size <= 0:
        return
    fresh = predict_many(np.asarray(images)[:sample_size])
    if not np.array_equal(predictions[:sample_size], fresh):
        raise ValueError(
            "Jelly prediction cache does not match the current program or input data; "
            "rerun `uv run python -m mnist_golf.evaluate --jelly run`."
        )


@lru_cache(maxsize=1)
def _compiled_program():
    code = "".join(ji.code_page[b] for b in decode_jelly_bytes())
    return ji.parse_code(code)[-1]


@lru_cache(maxsize=1)
def _score_program():
    """Prefix of the published chain that stops just before the argmax.

    The final two links of the 130-character program turn the ten class scores
    into a 1-based maximum index and then decrement it to the 0-based digit.
    Keeping links 0..5 yields those same ten scores; no source byte changes.
    """
    top = _compiled_program()[0]
    return [ji.create_chain(top.chain[:6], -1)]


def scores_one(image: np.ndarray) -> np.ndarray:
    """Return the ten class scores computed by the 130-byte Jelly program.

    The published program ends in ``argmax`` (``M`` followed by ``’``), so it
    only exposes a digit. Its preceding links already produce the ten scores;
    this helper evaluates that verified prefix for the demo's distribution
    view. Higher scores win, and ``argmax(scores)`` equals :func:`predict_one`.
    """
    image = _validated_image(image)
    result = ji.variadic_chain(_score_program(), [image.astype(int).tolist()])
    scores = np.asarray(result, dtype=np.float64)
    if scores.shape != (10,):
        raise ValueError(f"Unexpected Jelly score output: {scores!r}")
    return scores


def predict_one(image: np.ndarray) -> int:
    """Run the Jelly program on one 28x28 grayscale image."""
    image = _validated_image(image)
    # Jelly needs plain Python integers and a nested 28x28 list (not a flat 784
    # vector; a flat vector makes the program broadcast over rows).
    result = ji.variadic_chain(_compiled_program(), [image.astype(int).tolist()])
    if isinstance(result, (list, tuple)):
        if len(result) != 1:
            raise ValueError(f"Unexpected Jelly output: {result!r}")
        result = result[0]
    return int(result)


def predict_many(images: np.ndarray, *, progress: int = 0) -> np.ndarray:
    """Run the Jelly program on a batch of images, returning int16 predictions."""
    images = validate_image_batch(images)
    predictions = np.empty(len(images), dtype=np.int16)
    for index, image in enumerate(images):
        predictions[index] = predict_one(image)
        if progress and (index + 1) % progress == 0:
            print(f"Jelly: {index + 1}/{len(images)}", flush=True)
    return predictions


def describe() -> dict[str, int | str]:
    raw = decode_jelly_bytes()
    return {
        "jelly_chars": len(JELLY_130),
        "jelly_codepage_bytes": len(raw),
        "utf8_bytes": len(JELLY_130.encode("utf-8")),
        "source_url": _TWEET_130_URL,
    }


if __name__ == "__main__":
    print(describe())
    print("opcode hex prefix:", decode_jelly_bytes()[:16].hex())
