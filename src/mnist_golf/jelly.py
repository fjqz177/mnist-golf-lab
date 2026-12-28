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


@lru_cache(maxsize=1)
def _compiled_program():
    code = "".join(ji.code_page[b] for b in decode_jelly_bytes())
    return ji.parse_code(code)[-1]


def predict_one(image: np.ndarray) -> int:
    """Run the Jelly program on one 28x28 grayscale image."""
    image = np.asarray(image)
    if image.shape != (28, 28):
        raise ValueError(f"Expected a 28x28 image, got {image.shape}")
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
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError(f"Expected shape (N, 28, 28), got {images.shape}")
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
