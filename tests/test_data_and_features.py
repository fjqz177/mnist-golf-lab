from __future__ import annotations

import numpy as np

from mnist_golf.features import (
    derivatives,
    extract_features_one,
    product_map,
    transformed_map,
)


def test_mnist_shapes_and_first_labels(mnist):
    x_train, y_train, x_test, y_test = mnist
    assert x_train.shape == (60000, 28, 28)
    assert x_test.shape == (10000, 28, 28)
    assert y_train.shape == (60000,) and y_test.shape == (10000,)
    assert x_train.dtype == np.uint8 and x_test.dtype == np.uint8
    assert y_test[:10].tolist() == [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
    assert np.unique(y_train).tolist() == list(range(10))


def test_derivative_tensor_structure(mnist):
    image = mnist[2][0]
    first, second = derivatives(image)
    assert first.shape == (2, 28, 28)
    assert second.shape == (3, 2, 28, 28)
    assert product_map(image).shape == (3, 2, 28, 28)
    assert transformed_map(image).shape == (3, 2, 28, 54)
    # The second gradient's axis-0 finite difference duplicates one channel
    # and equals G[1] - G[0].
    assert np.array_equal(second[0, 0], second[0, 1])
    assert np.allclose(second[0, 0], first[1] - first[0])
    # Interior mixed partials agree regardless of difference order.
    assert np.allclose(second[1, 1], second[2, 0])


def test_irfftn_is_four_axis_and_54_long(mnist):
    z = product_map(mnist[2][0])
    y = np.fft.irfftn(z)
    assert y.shape == (3, 2, 28, 54)
    assert np.allclose(y, np.fft.irfftn(z, axes=(0, 1, 2, 3)))
    # It is NOT the 2-D transform of the last two axes.
    assert not np.allclose(y, np.fft.irfftn(z, axes=(2, 3)))
    # Exact decomposition documented in docs/02-math.md.
    c = np.fft.ifftn(z, axes=(0, 1, 2))
    expected = np.fft.irfft(c, n=54, axis=-1)
    assert np.allclose(y, expected, atol=1e-9)


def test_closed_form_irfft_formula(mnist):
    c = np.fft.ifftn(product_map(mnist[2][0]), axes=(0, 1, 2))
    y = np.fft.irfft(c, n=54, axis=-1)
    n = np.arange(54)
    total = (
        np.real(c[..., 0])[..., None] + ((-1.0) ** n) * np.real(c[..., 27])[..., None]
    )
    for k in range(1, 27):
        total = total + 2 * np.real(
            c[..., k][..., None] * np.exp(2j * np.pi * k * n / 54)
        )
    assert np.allclose(total / 54, y, atol=1e-9)


def test_feature_selection_mapping_and_147_inclusion(mnist, features_154, features_147):
    image = mnist[2][0]
    _, second = derivatives(image)
    y = np.fft.irfftn(image * second)
    yt = y.T  # (n=54, r=28, beta=2, alpha=3)
    # C-order: index = 168*n + 6*r + 3*beta + alpha before row truncation.
    full = np.array(
        [
            yt[n, r, beta, alpha]
            for n in range(4)
            for r in range(3)
            for beta in range(2)
            for alpha in range(3)
        ]
    )
    selected54 = np.array(
        [
            yt[n, r, beta, alpha]
            for n in range(3)
            for r in range(3)
            for beta in range(2)
            for alpha in range(3)
        ]
    )
    assert np.array_equal(extract_features_one(image, "154"), full[:57])
    assert np.array_equal(extract_features_one(image, "147"), selected54)
    assert np.array_equal(selected54, full[:54])
    assert np.allclose(extract_features_one(image, "154"), features_154[2][0])
    assert np.allclose(extract_features_one(image, "147"), features_147[2][0])

    f154_train, _, f154_test, _ = features_154
    f147_train, _, f147_test, _ = features_147
    assert np.array_equal(f154_train[:, :54], f147_train)
    assert np.array_equal(f154_test[:, :54], f147_test)
    assert f154_train.shape == (60000, 57)
    assert f147_train.shape == (60000, 54)
