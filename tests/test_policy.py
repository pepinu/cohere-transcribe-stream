"""The streaming policy on a scripted model: no weights needed. The fake decoder returns a hypothesis chosen by the
test for each window, so each test states exactly what the model 'heard' and checks what the policy shows."""
import time

import numpy as np
import pytest
import torch

from ctstream.model import SR
from ctstream.stream import (
    EventTicks,
    LocalAgreement,
    best_cut,
    common_prefix,
    simulate,
    spread_spans,
    tokens_to_words,
    trailing_silence,
)

WS = "▁"


class Tokenizer:
    """Token ids are indices into a growing vocabulary; '▁' marks a word start, as in SentencePiece."""

    all_special_ids = [0]

    def __init__(self):
        self.vocab = ["<prompt>"]

    def ids(self, text: str) -> list[int]:
        """'▁ala ▁ma ▁ko ta' -> one id per space-separated piece."""
        out = []
        for piece in text.split():
            if piece not in self.vocab:
                self.vocab.append(piece)
            out.append(self.vocab.index(piece))
        return out

    def convert_ids_to_tokens(self, i):
        return self.vocab[i]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab[i] for i in ids if i not in self.all_special_ids).replace(WS, " ")


class Processor:
    """align_word_timestamps returns the word spans the test sets in `spans`, or raises `error`."""

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.spans = None
        self.mask_shape = None
        self.error = None          # an exception to raise instead

    def align_word_timestamps(self, text, logits, attention_mask, language):
        self.mask_shape = tuple(attention_mask.shape)
        if self.error is not None:
            raise self.error
        return {"chunks": [{"text": w, "timestamp": span} for w, span in zip(text.split(), self.spans)]}


class ScriptedCore:
    """script(seconds of audio in the window) gives the full transcript of the window; decode() returns its tokens
    after the forced prefix, as the real decoder does."""

    def __init__(self, tok, script):
        self.tok, self.script = tok, script
        self.forced = []

    def prompt_ids(self, tok, lang):
        return [0]

    def encode(self, feats, want_ctc=False):
        return (feats, torch.zeros(len(feats) // 8, 10)) if want_ctc else feats

    def decode(self, enc, prefix):
        self.forced.append(self.tok.decode(prefix[1:]))
        ids = self.tok.ids(self.script(enc.shape[0] / 100))
        assert ids[: len(prefix) - 1] == prefix[1:], "the hypothesis must continue the forced prefix"
        return ids[len(prefix) - 1:]


def features(audio: torch.Tensor):
    return torch.zeros(len(audio) // 160, 128)


def policy(script, **kw):
    """A policy over a scripted core; settings not given are the ones these tests were written for."""
    proc = Processor()
    core = ScriptedCore(proc.tokenizer, script)
    return LocalAgreement(core, features, proc, "pl", **(dict(max_win=20.0, keep=6.0, agree=2, eos_sil=0.4) | kw)), core


def speech(seconds, silence=0.0):
    """Loud noise (speech) followed by near silence."""
    rng = np.random.default_rng(0)
    return np.concatenate([0.3 * rng.standard_normal(int(seconds * SR)),
                           1e-4 * rng.standard_normal(int(silence * SR))]).astype(np.float32)


# ---------------------------------------------------------------- pure helpers

def test_tokens_group_into_words_at_word_starts_and_drop_special_tokens():
    tok = Tokenizer()
    ids = [0] + tok.ids("▁ala ▁ma ▁ko ta")
    assert [w for w, _ in tokens_to_words(tok, ids)] == ["ala", "ma", "kota"]
    assert tokens_to_words(tok, [0]) == []


def test_common_prefix_compares_token_ids():
    a = [("ala", [1]), ("ma", [2]), ("kota", [3])]
    assert common_prefix(a, a) == 3
    assert common_prefix(a, [("ala", [1]), ("ma", [9])]) == 1
    assert common_prefix(a, []) == 0


def test_trailing_silence_measures_the_quiet_end():
    assert trailing_silence(speech(1.0, 0.6)) == pytest.approx(0.57)  # whole 30 ms frames after the last loud one
    assert trailing_silence(speech(0.06, 0.06)) == pytest.approx(0.06)  # 4 frames: just long enough to judge
    assert trailing_silence(np.concatenate([speech(1.0), np.zeros(9600, np.float32)])) == pytest.approx(0.57)
    assert trailing_silence(speech(1.0)) < 0.04
    assert trailing_silence(np.zeros(SR, np.float32)) == 0.0     # no speech at all
    assert trailing_silence(speech(0.05)) == 0.0                  # too short to judge


def test_best_cut_prefers_the_widest_pause_that_keeps_enough_audio():
    spans = [(0.0, 1.0), (1.2, 2.0), (3.0, 4.0), (4.1, 5.0)]
    assert best_cut(spans, [True] * 4, window_s=12.0, keep=6.0) == (1, 1.0)   # the 1 s pause after unit 1
    assert best_cut(spans, [True] * 4, window_s=12.0, keep=9.0) == (1, 1.0)   # 12 - 2.0 >= 9
    assert best_cut(spans, [True] * 4, window_s=12.0, keep=10.5) == (0, pytest.approx(0.2))  # only unit 0 leaves 10.5 s
    assert best_cut(spans, [True] * 4, window_s=12.0, keep=11.5) is None
    assert best_cut(spans, [True] * 4, window_s=12.0, keep=10.0) == (1, 1.0)  # exactly keep s left: allowed


def test_best_cut_never_splits_a_word_and_takes_the_latest_of_equal_pauses():
    split = [(0.0, 1.0), (2.0, 2.5), (2.6, 3.0)]              # unit 0 does not end its word: its pause is not a cut
    assert best_cut(split, [False, True, True], window_s=20.0, keep=6.0) == (1, pytest.approx(0.1))
    equal = [(0.0, 1.0), (1.5, 2.0), (2.5, 3.0)]
    assert best_cut(equal, [True, True, True], window_s=20.0, keep=6.0) == (1, 0.5)


def test_spread_spans_gives_continuations_their_word_span_and_unlabelled_words_the_previous_end():
    groups = [[0, 1], [2], [3]]
    spans = spread_spans(groups, {0: (0.5, 1.0), 2: (2.0, 2.5)}, 4)
    assert spans == [(0.5, 1.0), (0.5, 1.0), (1.0, 1.0), (2.0, 2.5)]


# ---------------------------------------------------------------- LocalAgreement

def test_words_become_final_when_two_hypotheses_agree():
    hyps = iter(["▁ala ▁ma", "▁ala ▁ma ▁kota", "▁ala ▁ma ▁kota ▁i"])
    p, _ = policy(lambda s: next(hyps), eos_sil=0)
    audio = speech(3.0)
    assert p.step(audio, SR) == ([], ["ala", "ma"])
    assert p.step(audio, 2 * SR) == (["ala"], ["ma", "kota"])         # 'ma' ends one hypothesis: it may still grow
    assert p.step(audio, 3 * SR) == (["ala", "ma"], ["kota", "i"])


def test_identical_hypotheses_commit_everything():
    p, _ = policy(lambda s: "▁ala ▁ma", eos_sil=0)
    audio = speech(2.0)
    p.step(audio, SR)
    assert p.step(audio, 2 * SR) == (["ala", "ma"], [])


def test_final_words_are_forced_as_the_decoder_prefix():
    p, core = policy(lambda s: "▁ala ▁ma ▁kota", eos_sil=0)
    audio = speech(3.0)
    for k in (1, 2, 3):
        p.step(audio, k * SR)
    assert core.forced == ["", "", " ala ma kota"]


def test_the_last_step_commits_everything():
    p, _ = policy(lambda s: "▁ala ▁ma", eos_sil=0)
    assert p.step(speech(1.0), SR, last=True) == (["ala", "ma"], [])


def test_trailing_silence_commits_pending_words():
    p, _ = policy(lambda s: "▁ala ▁ma", eos_sil=0.4)
    audio = speech(1.0, silence=0.5)
    assert p.step(audio, len(audio)) == (["ala", "ma"], [])


def test_endpointing_can_be_turned_off():
    p, _ = policy(lambda s: "▁ala ▁ma", eos_sil=0)
    audio = speech(1.0, silence=0.5)
    assert p.step(audio, len(audio)) == ([], ["ala", "ma"])


def test_word_pieces_are_shown_joined():
    p, _ = policy(lambda s: "▁ko ta ▁ma ▁ps a", eos_sil=0)
    assert p.step(speech(1.0), SR, last=True) == (["kota", "ma", "psa"], [])


def test_too_short_audio_gives_no_words():
    p, _ = policy(lambda s: "▁ala", eos_sil=0)
    assert p.step(speech(0.15), int(0.15 * SR)) == ([], [])
    assert p.step(speech(0.16), int(0.16 * SR)) == ([], ["ala"])   # 16 feature frames: decoded


def test_a_long_window_is_cut_in_the_widest_pause_after_a_final_word():
    # the window ends mid-word ('ko'), which is finalised; the next hypotheses continue it ('ta')
    p, _ = policy(lambda s: "▁ala ▁ma ▁ko" if s <= 5 else "▁ala ▁ma ▁ko ta ▁i ▁psa", eos_sil=0, max_win=8.0,
                  keep=3.0)
    audio = speech(20.0)
    for t in (4, 5, 6, 7):                                    # identical pairs: all words final
        p.step(audio, t * SR)
    assert [w for w, _ in p.in_window] == ["ala", "ma", "ko", "ta", "i", "psa"]
    # word spans (ko|ta is one word); pauses after them: 0.1, 0.6, 0.8 (widest), 0.1, none
    p.proc.spans = [(0.0, 1.0), (1.1, 2.0), (2.6, 3.0), (3.8, 4.0), (4.1, 4.5)]
    p.step(audio, 9 * SR)
    assert p.cut == int(3.4 * SR)                              # in the middle of the 3.0-3.8 s pause, after 'ta'
    assert [w for w, _ in p.in_window] == ["i", "psa"]
    assert p.proc.mask_shape == (1, 9 * 100)                   # the aligner sees the window's feature frames
    assert p.n_trim_fail == 0


def test_the_last_step_never_trims():
    p, _ = policy(lambda s: "▁ala ▁ma", eos_sil=0, max_win=5.0, keep=2.0)
    p.step(speech(6.0), 6 * SR, last=True)
    assert p.cut == 0 and p.n_trim_fail == 0


def test_a_window_exactly_at_the_limit_is_not_trimmed():
    p, _ = policy(lambda s: "▁ala", eos_sil=0, max_win=5.0, keep=2.0)
    p.step(speech(5.0), 5 * SR)
    assert p.cut == 0 and p.n_trim_fail == 0


def test_a_long_window_without_final_words_keeps_the_last_seconds():
    p, _ = policy(lambda s: "▁ala", eos_sil=0, max_win=5.0, keep=2.0)
    p.step(speech(6.0), 6 * SR)
    assert p.n_trim_fail == 1 and p.cut == 4 * SR


def test_a_trim_the_aligner_cannot_place_counts_a_failure_and_keeps_the_window():
    p, _ = policy(lambda s: "▁ala ▁ma ▁kota", eos_sil=0, max_win=5.0, keep=2.0)
    audio = speech(6.0)
    p.step(audio, 3 * SR)
    p.step(audio, 4 * SR)
    p.proc.spans = []                                           # no word placed
    p.step(audio, 6 * SR)
    assert p.n_trim_fail == 1 and p.cut == 0


def test_a_trim_the_aligner_rejects_counts_a_failure_and_keeps_the_window():
    p, _ = policy(lambda s: "▁ala ▁ma ▁kota", eos_sil=0, max_win=5.0, keep=2.0)
    audio = speech(6.0)
    p.step(audio, 3 * SR)
    p.step(audio, 4 * SR)
    p.proc.error = RuntimeError("targets longer than the input")  # what forced alignment raises
    p.step(audio, 6 * SR)
    assert p.n_trim_fail == 1 and p.cut == 0


def test_a_broken_installation_is_an_error_not_a_failed_trim():
    p, _ = policy(lambda s: "▁ala ▁ma ▁kota", eos_sil=0, max_win=5.0, keep=2.0)
    audio = speech(6.0)
    p.step(audio, 3 * SR)
    p.step(audio, 4 * SR)
    p.proc.error = ImportError("align_word_timestamps requires the torchaudio library")
    with pytest.raises(ImportError, match="torchaudio"):
        p.step(audio, 6 * SR)


def test_a_window_past_the_hard_limit_is_cut_and_its_words_finalised():
    seen = []
    p, _ = policy(lambda s: seen.append(s) or "▁ala ▁ma ▁kota", eos_sil=0, max_win=5.0, keep=2.0)
    audio = speech(30.0)
    p.step(audio, 3 * SR)
    p.step(audio, 4 * SR)                                      # all three words final
    p.proc.spans = []                                          # from now on the aligner places nothing
    for t in range(6, 16):
        p.step(audio, t * SR)                                  # trims fail; at 15 s: at the hard limit, not past it
    assert p.n_trim_fail == 10 and p.n_hard_cut == 0
    final, partial = p.step(audio, 16 * SR)
    assert p.n_hard_cut == 1 and p.cut == 14 * SR
    assert seen[-2:] == [pytest.approx(14.0), pytest.approx(2.0)]   # the cut-off audio up to t - keep, then the rest
    assert final == ["ala", "ma", "kota"] and partial == ["ala", "ma", "kota"]
    p.step(audio, 20 * SR)                                     # 6 s from the new start: far from the hard limit
    assert p.n_hard_cut == 1 and p.cut == 14 * SR


# ---------------------------------------------------------------- EventTicks and simulate

def test_event_ticks_decode_every_hop():
    calls = []
    p, _ = policy(lambda s: calls.append(s) or "▁ala ▁ma", eos_sil=0.4)
    ticks = EventTicks(p, hop=1.0)
    audio = speech(3.5)
    for k in range(1, 36):
        ticks.step(audio, int(k * 0.1 * SR))
    assert calls == [pytest.approx(1.0), pytest.approx(2.0), pytest.approx(3.0)]


def test_event_ticks_finalise_at_a_pause_between_hops_once():
    calls = []
    p, _ = policy(lambda s: calls.append(s) or "▁ala ▁ma", eos_sil=0.4)
    ticks = EventTicks(p, hop=1.0)
    audio = speech(1.0, silence=2.0)
    shown = [ticks.step(audio, int(k * 0.1 * SR)) for k in range(1, 27)]
    assert calls[0] == pytest.approx(1.0)
    assert calls[1] == pytest.approx(1.45, abs=0.06)   # 0.4 s of silence (in 30 ms frames) after 1.0 s
    assert calls[2] == pytest.approx(calls[1] + 1.0, abs=0.01)   # then back to one step per hop
    assert shown[-1] == (["ala", "ma"], [])


def test_event_ticks_do_not_poll_for_endpoints_when_endpointing_is_off():
    calls = []
    p, _ = policy(lambda s: calls.append(s) or "▁ala ▁ma", eos_sil=0)
    ticks = EventTicks(p, hop=1.0)
    audio = speech(1.0, silence=2.0)
    for k in range(1, 30):
        ticks.step(audio, int(k * 0.1 * SR))
    assert calls == [pytest.approx(1.0), pytest.approx(2.0)]


def test_event_ticks_skip_pauses_with_nothing_pending():
    calls = []
    p, _ = policy(lambda s: calls.append(s) or "▁ala ▁ma", eos_sil=0.4)
    ticks = EventTicks(p, hop=1.0)
    audio = speech(2.2, silence=1.5)                          # words final by agreement at 2.0 s, then a pause
    for k in range(1, 36):
        ticks.step(audio, int(k * 0.1 * SR))
    assert calls == [pytest.approx(1.0), pytest.approx(2.0), pytest.approx(3.0)]


def test_event_ticks_fire_once_per_pause_and_again_at_the_next():
    calls = []
    p, _ = policy(lambda s: calls.append(s) or ("▁ala ▁ma ▁x" if s > 2.4 else "▁ala ▁ma"), eos_sil=0.4)
    ticks = EventTicks(p, hop=1.0)
    audio = np.concatenate([speech(1.0, silence=2.0), speech(1.0, silence=1.0)])
    for k in range(1, 50):
        ticks.step(audio, int(k * 0.1 * SR))
    pause1 = [c for c in calls if 1.0 < c < 3.0]
    pause2 = [c for c in calls if 4.0 < c < 5.0]
    # first pause: the endpoint step, then the hop step 1 s later that hears 'x' in the silence: no second endpoint
    assert pause1 == [pytest.approx(1.45, abs=0.06), pytest.approx(2.45, abs=0.06)]
    assert pause2 and pause2[0] == pytest.approx(4.45, abs=0.06)   # re-armed by the speech in between


def test_simulate_queues_outputs_behind_compute():
    lasts = []

    def step(audio, t, last):
        lasts.append(last)
        return [str(t)], []
    ticks = simulate(step, np.zeros(SR + 100, np.float32), poll=0.25, sync=lambda: None)
    assert [tk.t for tk in ticks] == [0.25, 0.5, 0.75, 1.0, (SR + 100) / SR]   # the tail is a last, short step
    assert lasts == [False, False, False, False, True]
    assert all(0 <= tk.compute < 0.5 and tk.t <= tk.emit < tk.t + 0.5 for tk in ticks)
    assert all(b.emit >= a.emit for a, b in zip(ticks, ticks[1:]))
    assert ticks[-1].final == [str(SR + 100)]


def test_simulate_makes_a_slow_device_queue():
    def step(audio, t, last):
        time.sleep(0.3)
        return [], []
    ticks = simulate(step, np.zeros(SR, np.float32), poll=0.25, sync=lambda: None)
    assert ticks[-1].emit >= 4 * 0.3                       # four steps of 0.3 s each, back to back
