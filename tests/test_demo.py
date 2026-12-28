from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mnist_golf.demo import MODELS, classify_all, preprocess_canvas
from mnist_golf.jelly import predict_one as predict_jelly
from mnist_golf.models import predict_147, predict_154


def test_preprocess_rejects_blank_canvas() -> None:
    with pytest.raises(ValueError, match="画布还是空的"):
        preprocess_canvas(Image.new("L", (280, 280), 0))


def test_preprocess_centers_and_fits_strokes() -> None:
    image = Image.new("L", (280, 280), 0)
    ImageDraw.Draw(image).rectangle((40, 30, 110, 230), fill=255)

    result = preprocess_canvas(image)

    assert result.shape == (28, 28)
    assert result.dtype == np.uint8
    assert result.min() == 0
    assert result.max() > 200
    ys, xs = np.nonzero(result)
    assert xs.max() - xs.min() + 1 <= 9
    assert ys.max() - ys.min() + 1 == 20
    assert ys.max() - ys.min() + 1 >= 18

    pixels = result.astype(np.float64)
    total = pixels.sum()
    center_y = (np.arange(28)[:, None] * pixels).sum() / total
    center_x = (np.arange(28)[None, :] * pixels).sum() / total
    assert abs(center_x - 13.5) < 1.5
    assert abs(center_y - 13.5) < 1.5


def test_classify_all_matches_original_models() -> None:
    image = np.zeros((28, 28), dtype=np.uint8)
    image[4:24, 12:16] = 255

    predictions = classify_all(image)

    assert [item.key for item in predictions] == [spec.key for spec in MODELS]
    assert [item.digit for item in predictions] == [
        int(predict_154(image[None, :, :])[0]),
        int(predict_147(image[None, :, :])[0]),
        int(predict_jelly(image)),
    ]
    assert all(0 <= item.digit <= 9 for item in predictions)
    assert all(item.elapsed_ms >= 0 for item in predictions)


def test_classify_all_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="28x28"):
        classify_all(np.zeros((28, 28, 1), dtype=np.uint8))
