"""Evaluation metrics: WER/CER with one normaliser for both sides, bootstrap CIs, paired differences, and the timing
and flicker of streamed words."""
from __future__ import annotations

import difflib
import re
import unicodedata

import jiwer
import numpy as np
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

_en, _basic = EnglishTextNormalizer(), BasicTextNormalizer()


# Keep bracketed text: both whisper normalisers delete everything inside (...) and [...], but FLEURS references put
# spoken words in parentheses, which would turn correct transcriptions of them into insertions.
_BRACKETS = re.compile(r"[()\[\]]")


def normalize(text: str, lang: str) -> str:
    text = _BRACKETS.sub(" ", text)
    t = _en(text) if lang == "en" else _basic(text)
    return " ".join(t.split())


def counts(ref: str, hyp: str, lang: str, unit: str = "word"):
    """(errors, ref_len) for one utterance after normalisation. unit: 'word' or 'char'."""
    r, h = normalize(ref, lang), normalize(hyp, lang)
    if unit == "char":
        r, h = r.replace(" ", ""), h.replace(" ", "")
        if not r:
            return len(h), 0
        o = jiwer.process_characters(r, h)
        return o.substitutions + o.deletions + o.insertions, len(r)
    if not r.split():
        return len(h.split()), 0
    o = jiwer.process_words(r, h)
    return o.substitutions + o.deletions + o.insertions, len(r.split())


def corpus_rate(err, n, n_boot=2000, seed=0):
    """Corpus error rate (sum err / sum n) with 95 % bootstrap CI over utterances."""
    err, n = np.asarray(err, float), np.asarray(n, float)
    rate = err.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err), size=(n_boot, len(err)))
    boots = err[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * rate, 100 * lo, 100 * hi


def paired_diff(err_a, err_b, n, n_boot=2000, seed=0):
    """Difference of corpus rates B - A on the same utterances, with paired bootstrap 95 % CI (percentage points)."""
    a, b, n = (np.asarray(x, float) for x in (err_a, err_b, n))
    d = (b.sum() - a.sum()) / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = (b[idx].sum(1) - a[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * d, 100 * lo, 100 * hi


def fmt(t):
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


# ------------------------------------------------------------------ streaming: timing and flicker of displayed words
def norm_word(w: str) -> str:
    """A word for alignment between transcripts: NFKC, case-folded, punctuation removed."""
    w = unicodedata.normalize("NFKC", w).casefold()
    return "".join(c for c in w if not unicodedata.category(c).startswith("P"))


def commit_times(ticks, n_words: int) -> list:
    """For each of the first n_words final words: when it became final (the emit time of the first tick whose final
    text has it), or None."""
    out, i = [], 0
    for tk in ticks:
        while i < n_words and len(tk.final) > i:
            out.append(tk.emit)
            i += 1
    return out + [None] * (n_words - i)


def stable_times(ticks, final: list[str]) -> list:
    """For each final word: when the displayed word at its position last changed to its final form (shown as partial
    or final), or None if it only appeared at the very end."""
    shown = [tk.final + tk.partial for tk in ticks]
    out = []
    for i, word in enumerate(final):
        t = None
        for tk, s in zip(reversed(ticks), reversed(shown)):
            if i >= len(s) or s[i] != word:
                break
            t = tk.emit
        out.append(t)
    return out


def erased_chars(ticks) -> int:
    """Characters removed from the displayed text (final + partial, space-joined) over the stream."""
    erased, prev = 0, ""
    for tk in ticks:
        disp = " ".join(tk.final + tk.partial)
        k = next((k for k, (c, d) in enumerate(zip(prev, disp)) if c != d), min(len(prev), len(disp)))
        erased += len(prev) - k
        prev = disp
    return erased


def word_latencies(final: list[str], times: list, ref_words: list) -> tuple[list, list]:
    """Latency of each final word that matches a reference word, relative to that word's end: (all matched words,
    the matched words that end a reference utterance). times[i] is when final[i] reached the state measured (None:
    never); ref_words are (word, start, end, ends_utterance)."""
    every, ends = [], []
    sm = difflib.SequenceMatcher(a=[norm_word(w) for w in final], b=[norm_word(w[0]) for w in ref_words],
                                 autojunk=False)
    for block in sm.get_matching_blocks():
        for d in range(block.size):
            t, (_, _, end, utt_final) = times[block.a + d], ref_words[block.b + d]
            if t is not None:
                every.append(t - end)
                if utt_final:
                    ends.append(t - end)
    return every, ends


def percentile_ci(per_stream, q, n_boot=1000, seed=0):
    """Percentile q of the pooled per-word values of all streams, with a 95 % bootstrap CI over streams.
    (nan, nan, nan) if there are no values."""
    lists = [np.asarray(v) for v in per_stream]
    if not any(len(v) for v in lists):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(np.percentile(np.concatenate(lists), q))
    boot = []
    for _ in range(n_boot):
        sample = [lists[i] for i in rng.integers(0, len(lists), len(lists)) if len(lists[i])]
        if sample:
            boot.append(np.percentile(np.concatenate(sample), q))
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ------------------------------------------------------------------ one stream, and a corpus of streams
def score_stream(ticks, ref: str, offline: str, ref_words: list, lang: str) -> dict:
    """Accuracy, latency, flicker and compute of one simulated stream (the ticks of stream.simulate).

    ref: the reference transcript; offline: the model's offline transcript of the same audio; ref_words: the offline
    words with their times in the stream, (word, start, end, ends_utterance)."""
    final = ticks[-1].final + ticks[-1].partial
    hyp = " ".join(final)
    lat_final, lat_endpoint = word_latencies(final, commit_times(ticks, len(final)), ref_words)
    lat_stable, _ = word_latencies(final, stable_times(ticks, final), ref_words)
    first = next((tk.emit for tk in ticks if tk.final or tk.partial), None)
    err, n = counts(ref, hyp, lang)
    cerr, cn = counts(ref, hyp, lang, "char")
    compute = [tk.compute for tk in ticks]
    return dict(
        hyp=hyp, err=err, n=n, err_off=counts(ref, offline, lang)[0],
        err_vs_off=counts(offline, hyp, lang)[0], n_off=counts(offline, offline, lang)[1],
        cerr=cerr, cn=cn, cerr_off=counts(ref, offline, lang, "char")[0],
        compute=sum(compute), step_p95=float(np.percentile(compute, 95)),
        erased=erased_chars(ticks), chars=len(hyp),
        lat_final=lat_final, lat_stable=lat_stable, lat_endpoint=lat_endpoint,
        lat_first=[first - ref_words[0][1]] if first is not None and ref_words else [],
    )


def summarize(streams: list[dict]) -> dict:
    """Corpus metrics of scored streams (score_stream records with a 'dur'), each with its 95 % bootstrap CI."""
    def col(k):
        return [s[k] for s in streams]

    n = col("n")
    out = dict(
        n=len(streams), audio_s=round(sum(col("dur")), 1),
        wer_stream=corpus_rate(col("err"), n), wer_offline=corpus_rate(col("err_off"), n),
        wer_delta=paired_diff(col("err_off"), col("err"), n),
        wer_vs_offline=corpus_rate(col("err_vs_off"), col("n_off")),
        cer_stream=corpus_rate(col("cerr"), col("cn")), cer_offline=corpus_rate(col("cerr_off"), col("cn")),
    )
    for name in ("final", "stable", "endpoint"):
        for q in (50, 95):
            out[f"{name}_p{q}"] = percentile_ci(col(f"lat_{name}"), q)
    out["first_p50"] = percentile_ci(col("lat_first"), 50)
    out.update(erased_per_char=sum(col("erased")) / max(1, sum(col("chars"))),
               rtf=sum(col("compute")) / sum(col("dur")), step_p95_max=max(col("step_p95")))
    return out
