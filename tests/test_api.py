"""The public API's contract on a scripted model (no weights): what a caller sees in each Update, and what a `with`
block leaves behind."""
import numpy as np
import pytest

import ctstream
from ctstream.model import SR

from .test_policy import Processor, ScriptedCore, features, speech


def scripted_model(script):
    proc = Processor()
    return ctstream.Model(ScriptedCore(proc.tokenizer, script), features, proc, "cpu")


def comma_after_a_pause(seconds):
    """'ala ma' before a pause; afterwards a comma that continues 'ma' (no word start), then more words."""
    return "▁ala ▁ma" if seconds < 2.9 else "▁ala ▁ma , ▁kota ▁i ▁psa"


def feed(stream, audio, packet=1600):
    return [stream.feed(audio[i:i + packet]) for i in range(0, len(audio), packet)]


def test_new_pieces_add_up_to_final_even_when_a_mark_joins_the_last_word():
    audio = np.concatenate([speech(2.0, 0.8), speech(3.0)])
    stream = scripted_model(comma_after_a_pause).stream("pl")
    updates = feed(stream, audio) + [stream.close()]
    assert updates[-1].final == "ala ma, kota i psa"
    assert "".join(u.new for u in updates) == updates[-1].final
    for before, after in zip(updates, updates[1:]):
        assert after.final.startswith(before.final)


def test_text_is_final_followed_by_partial():
    audio = np.concatenate([speech(2.0, 0.8), speech(3.0)])
    stream = scripted_model(comma_after_a_pause).stream("pl")
    for u in feed(stream, audio):
        assert u.text == u.final + u.partial
    assert any(u.partial.startswith(",") for u in feed(scripted_model(comma_after_a_pause).stream("pl"), audio))


def test_a_with_block_keeps_the_complete_transcript():
    audio = speech(3.0)  # ends mid-speech: the last word is still partial when the block ends
    words = lambda s: "▁ala" if s < 1.5 else "▁ala ▁ma" if s < 2.5 else "▁ala ▁ma ▁kota"
    with scripted_model(words).stream("pl") as stream:
        last = feed(stream, audio)[-1]
    assert last.final != "ala ma kota"
    assert stream.update.final == "ala ma kota"


def test_closing_twice_returns_the_same_transcript():
    stream = scripted_model(lambda s: "▁ala ▁ma").stream("pl")
    feed(stream, speech(2.0))
    assert stream.close() == stream.close()
    with pytest.raises(RuntimeError, match="closed"):
        stream.feed(speech(0.1))


def test_config_is_passed_by_name():
    model = scripted_model(lambda s: "▁ala")
    with pytest.raises(TypeError):
        ctstream.StreamConfig(0.5, 0.1)
    with pytest.raises(TypeError):
        model.stream("pl", ctstream.StreamConfig())
    assert model.stream("pl", config=ctstream.StreamConfig(hop=0.5)).config.hop == 0.5


def test_model_device_is_read_only():
    model = scripted_model(lambda s: "▁ala")
    with pytest.raises(AttributeError):
        model.device = "cuda"
    assert repr(model) == "<ctstream.Model device='cpu'>"


@pytest.mark.parametrize("language, hint", [("ja", "without spaces"), ("zh", "without spaces"),
                                            ("EN", "'en'"), ("en-US", "'en'"), ("xx", "supported:")])
def test_language_errors_say_what_to_do(language, hint):
    with pytest.raises(ValueError, match=hint):
        scripted_model(lambda s: "▁ala").stream(language)


@pytest.mark.parametrize("bad, hint", [(b"\x00\x01", "np.frombuffer"), (np.zeros(4, np.int32), "astype"),
                                       (np.array([0.0, np.nan], np.float32), "finite")])
def test_audio_errors_say_what_to_do(bad, hint):
    stream = scripted_model(lambda s: "▁ala").stream("pl")
    with pytest.raises((TypeError, ValueError), match=hint):
        stream.feed(bad)


@pytest.mark.parametrize("kw", [dict(agreement=2.5), dict(endpoint_silence=float("nan")), dict(hop="1"),
                                dict(poll=True), dict(window=float("inf"))])
def test_config_rejects_values_of_the_wrong_kind(kw):
    with pytest.raises((TypeError, ValueError)):
        ctstream.StreamConfig(**kw)


def test_audio_rate_is_16_khz():
    assert ctstream.SAMPLE_RATE == SR == 16000
