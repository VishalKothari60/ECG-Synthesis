import pytest

from src.data.mitbih import missing_records
from src.utils.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def raw_dir(cfg):
    """Path to downloaded MIT-BIH data; skips data tests if it is not there."""
    path = cfg["paths"]["raw_data"]
    if missing_records(path):
        pytest.skip("MIT-BIH not downloaded; run scripts/download_data.py")
    return path
