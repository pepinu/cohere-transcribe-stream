"""Evaluation metrics. No model weights needed."""
import numpy as np
import pytest

from ctstream.metrics import (
    commit_times,
    corpus_rate,
    counts,
    erased_chars,
    normalize,
    paired_diff,
    percentile_ci,
    score_stream,
    stable_times,
    summarize,
    word_latencies,
)
from ctstream.stream import Tick


def tick(emit, final, partial=()):
    return Tick(t=emit, compute=0.0, emit=emit, final=list(final), partial=list(partial))


def test_normalisation_keeps_words_in_brackets_and_ignores_case_and_punctuation():
    assert normalize("Ala (ma) [kota]!", "pl") == "ala ma kota"
    assert normalize("Mr. Smith's", "en") == normalize("mister smith's", "en")


def test_counts_words_and_characters():
    assert counts("ala ma kota", "ala ma psa", "pl") == (1, 3)
    assert counts("ala ma kota i psa", "ola ma i psa lis kot", "pl") == (4, 5)    # 1 sub, 1 deletion, 2 insertions
    assert counts("ala ma kota", "ola mkota xy", "pl", "char") == (4, 9)         # 1 sub, 1 deletion, 2 insertions
    assert counts("ala ma kota", "ala ma kota", "pl", "char") == (0, 9)
    assert counts("", "coś", "pl") == (1, 0)           # an empty reference: every hypothesis word is an error


def test_corpus_rate_pools_errors_and_brackets_the_rate():
    rate, lo, hi = corpus_rate([3, 0, 0], [10, 10, 10])
    assert rate == pytest.approx(10.0)
    assert lo < rate < hi                                        # every utterance can be resampled
    assert corpus_rate([1, 1, 1], [10, 10, 10]) == (pytest.approx(10.0),) * 3


def test_paired_diff_is_b_minus_a():
    assert paired_diff([1, 1, 1], [2, 2, 2], [10, 10, 10]) == (pytest.approx(10.0),) * 3
    d, lo, hi = paired_diff([0, 0, 0], [3, 0, 0], [1, 1, 1])
    assert d == pytest.approx(100.0) and lo < d < hi


def test_commit_times_are_when_each_word_first_became_final():
    ticks = [tick(1.0, []), tick(2.0, ["a"]), tick(3.0, ["a", "b", "c"])]
    assert commit_times(ticks, 4) == [2.0, 3.0, 3.0, None]
    assert commit_times(ticks, 1) == [2.0]


def test_stable_times_are_when_the_shown_word_last_changed():
    ticks = [tick(1.0, [], ["a", "x"]), tick(2.0, [], ["a", "b"]), tick(3.0, ["a", "b"])]
    assert stable_times(ticks, ["a", "b"]) == [1.0, 2.0]
    assert stable_times([tick(1.0, []), tick(2.0, ["a"])], ["a"]) == [2.0]


def test_erased_chars_count_removed_display_text():
    ticks = [tick(1.0, [], ["ala", "mak"]), tick(2.0, ["ala"], ["ma", "kota"]), tick(3.0, ["ala", "ma", "kota"])]
    assert erased_chars(ticks) == 1                      # 'mak' -> 'ma kota': one character removed


def test_word_latencies_match_words_and_separate_utterance_ends():
    ref = [("Ala", 0.0, 0.5, False), ("ma", 0.6, 0.8, False), ("kota.", 0.9, 1.2, True)]
    every, ends = word_latencies(["ala", "ma", "psa", "kota"], [1.0, 1.5, 1.6, None], ref)
    assert every == [pytest.approx(0.5), pytest.approx(0.7)]   # 'kota' matched but never final; 'psa' unmatched
    assert ends == []
    every, ends = word_latencies(["ala", "ma", "kota"], [1.0, 1.5, 2.0], ref)
    assert ends == [pytest.approx(0.8)]


def test_percentile_ci_pools_words_and_resamples_streams():
    point, lo, hi = percentile_ci([[1.0, 2.0], [3.0], []], 50)
    assert point == 2.0 and lo <= point <= hi
    assert all(v != v for v in percentile_ci([[], []], 50))   # nan without data


def _tick(t, final, partial=(), compute=0.05):
    return Tick(t=t, compute=compute, emit=t + compute, final=list(final), partial=list(partial))


def test_score_stream_measures_one_stream():
    # offline words end at 0.5 s and 1.0 s; "ala" is shown at 0.5 s and final at 1.0 s, "ma" final at 2.0 s
    ref_words = [("ala", 0.1, 0.5, False), ("ma", 0.6, 1.0, True)]
    ticks = [_tick(0.5, [], ["ala"]), _tick(1.0, ["ala"], ["mam"]), _tick(2.0, ["ala", "ma"])]
    s = score_stream(ticks, ref="ala ma kota", offline="ala ma", ref_words=ref_words, lang="pl")
    assert s["hyp"] == "ala ma"
    assert (s["err"], s["n"], s["err_off"], s["err_vs_off"], s["n_off"]) == (1, 3, 1, 0, 2)
    assert s["lat_final"] == pytest.approx([0.55, 1.05])          # emit - word end
    assert s["lat_endpoint"] == pytest.approx([1.05])             # only the word that ends the utterance
    assert s["lat_stable"] == pytest.approx([0.05, 1.05])         # "ala" never changed after it first appeared
    assert s["lat_first"] == pytest.approx([0.45])                # first word shown, from the start of speech (0.1 s)
    assert (s["cerr_off"], s["cn"]) == (4, 9)                     # "ala ma" misses "kota"; spaces do not count
    assert s["erased"] == len("m")                                # "ala mam" -> "ala ma"
    assert s["compute"] == pytest.approx(0.15)


def test_score_stream_without_reference_times():
    s = score_stream([_tick(1.0, ["x"])], ref="x", offline="", ref_words=[], lang="en")
    assert s["lat_final"] == s["lat_first"] == []
    assert s["err"] == 0


def test_summarize_pools_streams():
    a = score_stream([_tick(1.0, ["ala", "ma"])], "ala ma", "ala ma", [("ala", 0, 0.5, False), ("ma", 0.5, 0.9, True)],
                     "pl")
    b = score_stream([_tick(1.0, ["kot"])], "pies", "kot", [("kot", 0, 0.5, True)], "pl")
    s = summarize([dict(dur=2.0, **a), dict(dur=2.0, **b)])
    assert s["n"] == 2 and s["audio_s"] == 4.0
    assert s["wer_stream"][0] == pytest.approx(100 / 3)                 # 1 error in 3 reference words
    assert s["wer_delta"][0] == pytest.approx(0.0)                       # same errors as offline
    assert s["endpoint_p50"][0] == pytest.approx(np.median([0.15, 0.55]))
    assert s["rtf"] == pytest.approx(0.1 / 4.0)
    assert s["erased_per_char"] == 0


def test_summarize_rates_erasures_per_final_character():
    a = score_stream([_tick(0.5, [], ["mam"]), _tick(1.0, ["ma"])], "ma", "ma", [("ma", 0, 0.5, True)], "pl")
    s = summarize([dict(dur=1.0, **a)])
    assert s["erased_per_char"] == pytest.approx(len("m") / len("ma"))


def test_summarize_survives_a_stream_with_no_final_text():
    a = score_stream([_tick(1.0, [])], "ala", "ala", [], "pl")
    assert summarize([dict(dur=1.0, **a)])["erased_per_char"] == 0
