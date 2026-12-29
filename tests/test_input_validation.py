from __future__ import annotations

import numpy as np
import pytest

from mnist_golf import demo
from mnist_golf.features import (
    extract_features_batch,
    extract_features_one,
    validate_image,
    validate_image_batch,
)
from mnist_golf.jelly import predict_many, predict_one, scores_one
from mnist_golf.models import (
    CODE_147,
    CODE_154,
    predict_147,
    predict_154,
    run_published_snippet,
)

_SINGLE_IMAGE_CALLS = [
    pytest.param(lambda image: extract_features_one(image), id="extract_features_one"),
    pytest.param(
        lambda image: run_published_snippet(CODE_154, image),
        id="run_published_snippet_154",
    ),
    pytest.param(
        lambda image: run_published_snippet(CODE_147, image),
        id="run_published_snippet_147",
    ),
    pytest.param(lambda image: demo.classify_all(image), id="classify_all"),
    pytest.param(lambda image: predict_one(image), id="jelly_predict_one"),
    pytest.param(lambda image: scores_one(image), id="jelly_scores_one"),
]

_BATCH_CALLS = [
    pytest.param(
        lambda images: extract_features_batch(images), id="extract_features_batch"
    ),
    pytest.param(lambda images: predict_154(images), id="predict_154"),
    pytest.param(lambda images: predict_147(images), id="predict_147"),
    pytest.param(lambda images: predict_many(images), id="jelly_predict_many"),
]

_NON_UINT8_IMAGES = [
    pytest.param(np.zeros((28, 28), dtype=np.float64), id="float64_zeros"),
    pytest.param(np.full((28, 28), 0.5, dtype=np.float64), id="normalized_float64"),
    pytest.param(np.zeros((28, 28), dtype=np.int64), id="int64_zeros"),
]

_NON_UINT8_BATCHES = [
    pytest.param(np.zeros((1, 28, 28), dtype=np.float64), id="float64_zeros"),
    pytest.param(np.zeros((2, 28, 28), dtype=np.int64), id="int64_zeros"),
]


def test_validate_image_accepts_uint8_and_rejects_other_inputs():
    image = np.zeros((28, 28), dtype=np.uint8)
    assert validate_image(image) is image
    with pytest.raises(TypeError, match="uint8"):
        validate_image(image.astype(np.float64))
    with pytest.raises(ValueError, match="28x28"):
        validate_image(np.zeros((1, 28, 28), dtype=np.uint8))


def test_validate_image_batch_accepts_uint8_and_rejects_other_inputs():
    batch = np.zeros((2, 28, 28), dtype=np.uint8)
    assert validate_image_batch(batch) is batch
    with pytest.raises(TypeError, match="uint8"):
        validate_image_batch(batch.astype(np.float64))
    with pytest.raises(ValueError, match=r"\(N, 28, 28\)"):
        validate_image_batch(np.zeros((28, 28), dtype=np.uint8))


@pytest.mark.parametrize("call", _SINGLE_IMAGE_CALLS)
@pytest.mark.parametrize("image", _NON_UINT8_IMAGES)
def test_single_image_entrypoints_reject_non_uint8(call, image):
    with pytest.raises(TypeError, match="uint8"):
        call(image)


@pytest.mark.parametrize("call", _SINGLE_IMAGE_CALLS)
@pytest.mark.parametrize(
    "image",
    [
        pytest.param(np.zeros((28, 27), dtype=np.uint8), id="two_dimensional"),
        pytest.param(np.zeros((28, 28, 1), dtype=np.uint8), id="three_dimensional"),
    ],
)
def test_single_image_entrypoints_reject_wrong_shape(call, image):
    with pytest.raises(ValueError, match="28x28"):
        call(image)


@pytest.mark.parametrize("call", _BATCH_CALLS)
@pytest.mark.parametrize("images", _NON_UINT8_BATCHES)
def test_batch_entrypoints_reject_non_uint8(call, images):
    with pytest.raises(TypeError, match="uint8"):
        call(images)


@pytest.mark.parametrize("call", _BATCH_CALLS)
@pytest.mark.parametrize(
    "images",
    [
        pytest.param(np.zeros((28, 28), dtype=np.uint8), id="not_three_dimensional"),
        pytest.param(np.zeros((2, 28, 27), dtype=np.uint8), id="wrong_image_size"),
        pytest.param(np.zeros((1, 1, 28, 28), dtype=np.uint8), id="four_dimensional"),
    ],
)
def test_batch_entrypoints_reject_wrong_shape(call, images):
    with pytest.raises(ValueError, match=r"\(N, 28, 28\)"):
        call(images)


@pytest.mark.parametrize("value", [0, 255])
def test_jelly_rejects_constant_images(value):
    image = np.full((28, 28), value, dtype=np.uint8)
    with pytest.raises(ValueError, match="non-constant"):
        predict_one(image)
    with pytest.raises(ValueError, match="non-constant"):
        scores_one(image)
    batch = np.full((2, 28, 28), value, dtype=np.uint8)
    with pytest.raises(ValueError, match="non-constant"):
        predict_many(batch)


def test_zero_uint8_image_is_valid_for_numpy_programs():
    image = np.zeros((28, 28), dtype=np.uint8)

    for predict in (predict_154, predict_147):
        result = predict(image[None, :, :])
        assert result.shape == (1,)
        assert 0 <= int(result[0]) <= 9

    assert extract_features_one(image).shape == (57,)
    assert extract_features_batch(image[None, :, :]).shape == (1, 57)


def test_non_constant_uint8_image_runs_all_models():
    image = np.zeros((28, 28), dtype=np.uint8)
    image[4:24, 12:16] = 255
    assert int(image.min()) == 0 and int(image.max()) == 255

    p154 = predict_154(image[None, :, :])
    p147 = predict_147(image[None, :, :])
    assert p154.shape == (1,) and 0 <= int(p154[0]) <= 9
    assert p147.shape == (1,) and 0 <= int(p147[0]) <= 9

    digit = predict_one(image)
    assert isinstance(digit, int)
    assert 0 <= digit <= 9
    scores = scores_one(image)
    assert scores.shape == (10,)
    assert int(np.argmax(scores)) == digit
