from __future__ import annotations

import pytest

from mnist_golf.data import load_mnist
from mnist_golf.features import load_or_build_features


@pytest.fixture(scope="session")
def mnist():
    return load_mnist()


@pytest.fixture(scope="session")
def features_154():
    return load_or_build_features(variant="154")


@pytest.fixture(scope="session")
def features_147():
    return load_or_build_features(variant="147")

