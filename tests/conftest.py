import os

import pytest
import soundfile as sf

CLIP = os.path.join(os.path.dirname(__file__), "data", "fleurs_pl_dev_1525_0.flac")


def pytest_configure(config):
    config.addinivalue_line("markers", "model: needs the model weights (downloaded from Hugging Face on first use)")


@pytest.fixture(scope="session")
def clip():
    x, sr = sf.read(CLIP, dtype="float32")
    assert sr == 16000
    return x
