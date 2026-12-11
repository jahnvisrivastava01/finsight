import pandas as pd
import pytest

from finsight import data
from finsight.features import add_features


@pytest.fixture(scope="session")
def raw():
    return data.load_raw()


@pytest.fixture(scope="session")
def df(raw):
    return add_features(data.clean(raw))
