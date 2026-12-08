"""End-to-end tests of the streaming API. They load the model (downloaded on first use) on the fastest available
device; the audio is a bundled 22.6 s FLEURS clip (tests/data/ATTRIBUTION.md), longer than the 20 s window."""
import numpy as np
import pytest

import ctstream
from ctstream.api import SAMPLE_RATE
from ctstream.metrics import counts

from .conftest import CLIP

pytestmark = pytest.mark.model
REF = ("Szerokie bulwary, przeszklone fronty budynków i nowoczesne galerie handlowe współistnieją z tradycyjnymi "
       "dachami krytymi czerwonymi dachówkami, rynkiem z XVIII wieku i starymi meczetami i kościołami, choć w mieście "
       "panuje atmosfera przywołująca bardziej śródziemnomorską Europę niż tradycyjną Turcję.")


def wer(hyp):
    errors, words = counts(REF, hyp, "pl")
    return errors / words


@pytest.fixture(scope="module")
def model():
    return ctstream.load()


@pytest.fixture(scope="module")
def audio(clip):
    return clip


def feed_in_packets(stream, x, seed=0):
    """Irregular packets of 20-150 ms, as a sound card delivers them."""
    rng = np.random.default_rng(seed)
    updates, i = [], 0
    while i < len(x):
        k = int(rng.integers(320, 2400))
        updates.append(stream.feed(x[i:i + k]))
        i += k
    updates.append(stream.close())
    return updates


def test_final_text_only_grows_and_new_is_the_increment(model, audio):
    updates = feed_in_packets(model.stream(language="pl"), audio)
    finals = [u.final for u in updates]
    for a, b in zip(finals, finals[1:]):
        assert b.startswith(a)
    assert "".join(u.new for u in updates) == finals[-1]
    assert updates[-1].partial == ""


def test_stream_matches_offline_transcript(model, audio):
    text = feed_in_packets(model.stream(language="pl"), audio)[-1].final
    offline = model.transcribe(audio, language="pl")
    assert wer(offline) < 0.1
    assert wer(text) < 0.1


def test_packet_size_does_not_change_the_result(model, audio):
    a = feed_in_packets(model.stream(language="pl"), audio, seed=0)[-1].final
    b = feed_in_packets(model.stream(language="pl"), audio, seed=1)[-1].final
    assert a == b


def test_closed_stream_refuses_audio(model, audio):
    s = model.stream(language="pl")
    s.close()
    with pytest.raises(RuntimeError):
        s.feed(audio[:1600])


def test_context_manager_closes(model, audio):
    with model.stream(language="pl") as s:
        s.feed(audio[: SAMPLE_RATE])
    with pytest.raises(RuntimeError):
        s.feed(audio[:1600])


def test_unknown_language_is_a_clear_error(model):
    with pytest.raises(ValueError, match="supported"):
        model.stream(language="xx")


def test_transcribe_accepts_a_path(audio):
    assert wer(ctstream.transcribe(CLIP, language="pl")) < 0.1


def test_stream_runs_the_evaluated_policy(model, audio):
    """The README's accuracy and latency numbers come from simulate(); the live API must produce the same text."""
    from ctstream.api import make_policy
    from ctstream.stream import simulate
    c = ctstream.StreamConfig()
    ticks = simulate(make_policy(model, "pl", c).step, audio, c.poll, lambda: None)
    expected = " ".join(ticks[-1].final + ticks[-1].partial)
    assert feed_in_packets(model.stream(language="pl"), audio)[-1].final == expected


def test_a_window_longer_than_the_limit_is_trimmed_at_a_word(model, audio):
    """The clip is longer than the 20 s window: the alignment head must place a cut (needs torchaudio)."""
    stream = model.stream(language="pl")
    feed_in_packets(stream, audio)
    policy = stream._policy
    assert policy.cut > 0 and policy.n_trim_fail == 0 and policy.n_hard_cut == 0
