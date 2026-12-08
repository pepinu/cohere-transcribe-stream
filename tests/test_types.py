"""Unit tests for the public value types and device selection. No model weights needed."""
import sys
import types

import numpy as np
import pytest

from ctstream import api
from ctstream.api import StreamConfig, Update, _as_samples


def test_default_config_is_the_evaluated_one():
    c = StreamConfig()
    assert (c.hop, c.poll, c.window, c.agreement, c.endpoint_silence) == (1.0, 0.1, 20.0, 2, 0.6)


@pytest.mark.parametrize("kw", [dict(hop=0), dict(poll=-0.1), dict(poll=2.0, hop=1.0), dict(window=40.0),
                                dict(window=5.0, keep=6.0), dict(agreement=1), dict(endpoint_silence=-1)])
def test_config_rejects_impossible_values(kw):
    with pytest.raises(ValueError):
        StreamConfig(**kw)


def test_config_names_the_value_that_is_wrong():
    with pytest.raises(ValueError, match="^hop"):
        StreamConfig(hop=0)


@pytest.mark.parametrize("kw", [dict(hop=5.0), dict(hop=0.5, poll=0.5), dict(keep=0.5), dict(window=24.0),
                                dict(window=6.5, keep=6.0), dict(agreement=2)])
def test_config_accepts_its_limits(kw):
    StreamConfig(**kw)


@pytest.mark.parametrize("kw", [dict(hop=5.01), dict(poll=0), dict(keep=0), dict(window=24.01),
                                dict(window=6.0, keep=6.0)])
def test_config_rejects_just_past_its_limits(kw):
    with pytest.raises(ValueError):
        StreamConfig(**kw)


def test_endpoint_silence_zero_turns_endpointing_off():
    assert StreamConfig(endpoint_silence=0).endpoint_silence == 0


def test_update_text_is_final_followed_by_partial():
    assert Update(final="ala ma", partial=" kota", new=" ma").text == "ala ma kota"
    assert Update(final="ala ma", partial=", kota", new="").text == "ala ma, kota"
    assert Update(final="", partial="kota", new="").text == "kota"


def test_update_is_immutable():
    u = Update(final="a", partial="", new="a")
    with pytest.raises(AttributeError):
        u.final = "b"


def test_samples_accepts_float_and_int16_mono():
    assert _as_samples(np.zeros(160, np.float64)).dtype == np.float32
    x = _as_samples(np.array([16384, -32768], np.int16))
    assert np.allclose(x, [0.5, -1.0])
    assert _as_samples(np.zeros((160, 1), np.float32)).shape == (160,)


@pytest.mark.parametrize("bad", [np.zeros((160, 2), np.float32), np.zeros(10, np.complex64), "audio"])
def test_samples_rejects_stereo_and_non_audio(bad):
    with pytest.raises((ValueError, TypeError)):
        _as_samples(bad)


@pytest.fixture
def machine(monkeypatch):
    """Pretend to be a given machine: machine(cuda=..., apple_silicon=..., mlx=..., mac=...)."""
    def pretend(cuda=False, apple_silicon=False, mlx=False, mac=None):
        monkeypatch.setattr("torch.cuda.is_available", lambda: cuda)
        mac = apple_silicon if mac is None else mac
        monkeypatch.setattr(api.platform, "system", lambda: "Darwin" if mac else "Linux")
        monkeypatch.setattr(api.platform, "machine", lambda: "arm64" if apple_silicon else "x86_64")
        mlx_pkg = types.ModuleType("mlx")
        mlx_pkg.core = types.ModuleType("mlx.core")
        monkeypatch.setitem(sys.modules, "mlx", mlx_pkg if mlx else None)
        monkeypatch.setitem(sys.modules, "mlx.core", mlx_pkg.core if mlx else None)
    return pretend


@pytest.mark.parametrize("cuda, apple_silicon, mlx, expected", [
    (True, False, False, "cuda"),
    (False, True, True, "mlx"),
    (False, True, False, "cpu"),    # Apple silicon without the mlx extra
    (False, False, True, "cpu"),    # mlx importable, but not on Apple silicon
    (False, False, False, "cpu"),
])
def test_auto_device_picks_the_fastest_available(machine, cuda, apple_silicon, mlx, expected):
    machine(cuda=cuda, apple_silicon=apple_silicon, mlx=mlx)
    assert api._pick_device("auto") == expected


def test_an_intel_mac_runs_on_the_cpu_even_with_mlx_installed(machine):
    machine(mac=True, apple_silicon=False, mlx=True)
    assert api._pick_device("auto") == "cpu"


@pytest.mark.parametrize("device", ["cuda", "mlx", "cpu"])
def test_explicit_device_is_kept(machine, device):
    machine(cuda=True, apple_silicon=True, mlx=True)
    assert api._pick_device(device) == device


def test_explicit_cuda_without_a_gpu_says_so(machine):
    machine(cuda=False)
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        api._pick_device("cuda")


@pytest.mark.parametrize("apple_silicon, mlx", [(False, True), (True, False)])
def test_explicit_mlx_without_apple_silicon_or_the_extra_says_how_to_get_it(machine, apple_silicon, mlx):
    machine(apple_silicon=apple_silicon, mlx=mlx)
    with pytest.raises(RuntimeError, match=r"ctstream\[mlx\]"):
        api._pick_device("mlx")


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="'auto', 'cuda', 'mlx' or 'cpu'"):
        api._pick_device("gpu")
