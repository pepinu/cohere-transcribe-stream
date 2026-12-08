"""The streaming policy, independent of the audio source.

A policy sees the audio [0, t] at each step and returns (final words, partial words). Internally a word is a unit of
(text, token ids): the decoded word with the tokens that produced it, so committed text can be forced back into the
decoder as a prefix.

LocalAgreement re-encodes a window [cut, t] at every step, decodes it with the committed in-window tokens forced as
the prefix, and commits the longest word prefix that the last `agreement` hypotheses share (after whisper_streaming,
Machacek et al. 2023). When the window grows past `window` seconds it is cut at the end of a committed word, located
by the model's alignment head. Trailing silence of `endpoint_silence` seconds commits everything pending
(endpointing). The names are StreamConfig's.

Endpointing runs on a finer clock than decoding: it only needs frame energies.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .model import SR

WS = "▁"  # SentencePiece word start


def tokens_to_words(tok, ids: list[int]) -> list[tuple[str, list[int]]]:
    """Group token ids into words at SentencePiece word starts. Special tokens are dropped."""
    words: list[list[int]] = []
    cur: list[int] = []
    special = set(tok.all_special_ids)
    for i in ids:
        if i in special:
            continue
        if tok.convert_ids_to_tokens(i).startswith(WS) and cur:
            words.append(cur)
            cur = []
        cur.append(i)
    if cur:
        words.append(cur)
    return [(tok.decode(w).strip(), w) for w in words]


def common_prefix(a, b) -> int:
    """Number of leading words with identical tokens."""
    n = 0
    for x, y in zip(a, b):
        if x[1] != y[1]:
            break
        n += 1
    return n


def trailing_silence(x: np.ndarray, frame=0.03, thr_db=12.0) -> float:
    """Seconds of non-speech at the end of x (frame energy over a 10th-percentile noise floor); 0 if no speech."""
    n = int(frame * SR)
    m = len(x) // n
    if m < 4:
        return 0.0
    e = 10 * np.log10(np.mean(x[: m * n].reshape(m, n) ** 2, 1) + 1e-10)
    speech = e > np.percentile(e, 10) + thr_db
    if not speech.any():
        return 0.0
    return (m - 1 - np.flatnonzero(speech)[-1]) * frame


class LocalAgreement:
    """Decoding policy. Times are in seconds; audio positions in absolute samples."""

    def __init__(self, core, features, processor, lang, max_win, keep, agree, eos_sil):
        self.core, self.features, self.proc, self.lang = core, features, processor, lang
        self.tok = processor.tokenizer
        self.max_win, self.keep, self.agree, self.eos_sil = max_win, keep, agree, eos_sil
        self.hard_win = min(max_win + 10.0, 34.0)  # < 450 encoder frames (36 s), the static cross-attention size
        self.prompt = core.prompt_ids(self.tok, lang)
        self.reset(0)

    def reset(self, start_sample: int):
        self.cut = start_sample    # window start
        self.final: list = []      # all committed words
        self.in_window: list = []  # committed words whose audio is inside the window (the forced prefix)
        self.hist: list = []       # the last hypotheses' uncommitted words
        self.partial: list = []
        self.n_trim_fail = 0       # trims the alignment could not place
        self.n_hard_cut = 0        # windows cut without alignment (fallback)

    def step(self, audio: np.ndarray, t: int, last: bool = False):
        if (t - self.cut) / SR > self.hard_win:
            self._hard_cut(audio, t)
        window = torch.from_numpy(audio[self.cut:t])
        window_s = len(window) / SR
        need_trim = window_s > self.max_win
        words, ctc, nfeat = self._hypothesis(window, want_alignment=need_trim)
        n = self._commit_count(words, window, last)
        self.final += words[:n]
        self.in_window += words[:n]
        self.partial = words[n:]
        self.hist = [h[n:] for h in self.hist if common_prefix(h, words) >= n]
        if need_trim and not last and ctc is not None:
            self._trim(ctc, nfeat, t, window_s)
        return self.display()

    def display(self):
        """(final words, partial words) as text. Units that continue the previous word (no word start) join it."""
        return self._merge(self.final), self._merge(self.partial)

    def _continues(self, ids) -> bool:
        """Whether a unit with these token ids continues the previous word (no SentencePiece word start)."""
        return bool(ids) and not self.tok.convert_ids_to_tokens(ids[0]).startswith(WS)

    def _word_groups(self, units) -> list[list[int]]:
        """Indices of units grouped into whole words."""
        groups: list[list[int]] = []
        for i, (_, ids) in enumerate(units):
            if groups and self._continues(ids):
                groups[-1].append(i)
            else:
                groups.append([i])
        return groups

    def transcript(self) -> tuple[str, str]:
        """(final text, final text followed by the partial guess). The second always starts with the first: a unit
        that continues a word (a comma after a finalised word) joins that word without a space."""
        words = lambda units: [w for w in self._merge(units) if w]  # a piece that decodes to nothing adds no space
        return " ".join(words(self.final)), " ".join(words(self.final + self.partial))

    def _merge(self, units) -> list[str]:
        return ["".join(units[i][0] for i in g) for g in self._word_groups(units)]

    def _commit_count(self, words, window: torch.Tensor, last: bool) -> int:
        """How many leading words of the new hypothesis become final: all of them at the end of the stream or at an
        endpoint (trailing silence), else those the last hypotheses agree on."""
        endpoint = bool(words) and self.at_endpoint(window.numpy())
        return len(words) if last or endpoint else self._agreed(words)

    def at_endpoint(self, window: np.ndarray) -> bool:
        """Whether the window ends in `eos_sil` seconds of non-speech. Never, when endpointing is off (0)."""
        return self.eos_sil > 0 and trailing_silence(window) >= self.eos_sil

    def _agreed(self, words) -> int:
        """How many leading words of `words` the last `agree` hypotheses share and may be committed."""
        self.hist = (self.hist + [words])[-self.agree:]
        if len(self.hist) < self.agree:
            return 0
        n = min(common_prefix(self.hist[0], h) for h in self.hist[1:])  # hist ends with words
        # The last agreed word may still grow (the next token can continue it): hold it back unless a later word
        # follows it in every hypothesis, or all hypotheses are identical (the audio grew and nothing changed).
        identical = all(h == words for h in self.hist)
        if n and any(len(h) <= n for h in self.hist) and not identical:
            n -= 1
        return n

    def _hypothesis(self, audio: torch.Tensor, want_alignment: bool):
        feats = self.features(audio)
        if feats.shape[0] < 16:  # < 0.16 s
            return [], None, None
        if want_alignment:
            enc, ctc = self.core.encode(feats, want_ctc=True)
        else:
            enc, ctc = self.core.encode(feats), None
        forced = [i for _, ids in self.in_window for i in ids]
        return tokens_to_words(self.tok, self.core.decode(enc, self.prompt + forced)), ctc, feats.shape[0]

    def _hard_cut(self, audio, t):
        """Fallback when trimming failed for too long: commit the hypothesis and restart the window near t."""
        words, _, _ = self._hypothesis(torch.from_numpy(audio[self.cut:t - int(self.keep * SR)]), want_alignment=False)
        self.final += words
        self.in_window, self.hist, self.partial = [], [], []
        self.cut = t - int(self.keep * SR)
        self.n_hard_cut += 1

    def _align(self, units, ctc, nfeat):
        """Per-unit (start, end) in seconds from the alignment head, or None.

        Units are merged into whole words first. Words without letters or digits (dashes, quotes) have no alignment
        label: they are left out and take the time of the word before them."""
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits
        groups = self._word_groups(units)
        texts = ["".join(units[i][0] for i in g) for g in groups]
        alnum = [k for k, text in enumerate(texts) if any(c.isalnum() for c in text)]
        if not alnum:
            return None
        try:
            res = self.proc.align_word_timestamps(
                " ".join(texts[k] for k in alnum),
                CohereAsrV2AlignmentLogits(word_timestamp_logits=ctc[None].float().cpu()),
                attention_mask=torch.ones(1, nfeat, dtype=torch.long), language=self.lang)
        except (ValueError, RuntimeError):  # text the forced alignment cannot place on these frames
            return None
        chunks = res["chunks"]
        if len(chunks) != len(alnum):
            return None
        return spread_spans(groups, {k: tuple(c["timestamp"]) for k, c in zip(alnum, chunks)}, len(units))

    def _trim(self, ctc, nfeat, t, window_s):
        """Cut the window at the end of a committed word, keeping >= keep s of audio; prefer the widest pause."""
        if not self.in_window:
            self.cut = t - int(self.keep * SR)
            self.n_trim_fail += 1
            return
        spans = self._align(self.in_window, ctc, nfeat)
        cut = None
        if spans is not None:
            nxt = [ids for _, ids in self.in_window[1:]] + [[]]
            ends_word = [not self._continues(ids) for ids in nxt]
            cut = best_cut(spans, ends_word, window_s, self.keep)
        if cut is None:
            self.n_trim_fail += 1
            return
        k, gap = cut
        self.cut += int((spans[k][1] + max(gap, 0) / 2) * SR)  # cut inside the pause
        self.in_window = self.in_window[k + 1:]
        self.hist = []


def spread_spans(groups: list[list[int]], word_spans: dict, n_units: int) -> list[tuple[float, float]]:
    """Per-unit spans from per-word spans: every unit of a word gets the word's span; a word without one (no
    alignment label) gets the zero-length span at the end of the word before it."""
    out, prev = [None] * n_units, (0.0, 0.0)
    for k, g in enumerate(groups):
        prev = word_spans.get(k, (prev[1], prev[1]))
        for i in g:
            out[i] = prev
    return out


def best_cut(spans, ends_word: list[bool], window_s: float, keep: float):
    """Where to cut a window of window_s seconds: (k, gap) for the unit k after which to cut and the pause that
    follows it, choosing the widest pause (the latest on ties) among word ends that leave >= keep s after them.
    None if no word end qualifies."""
    best, best_gap = None, -1.0
    for k, (_, end) in enumerate(spans):
        if not ends_word[k]:
            continue
        if window_s - end < keep:
            break
        gap = (spans[k + 1][0] if k + 1 < len(spans) else end) - end
        if gap >= best_gap:
            best, best_gap = k, gap
    return None if best is None else (best, best_gap)


class EventTicks:
    """Drives a LocalAgreement on a fine clock: a full decoding step every `hop` seconds of audio, plus one as soon as
    the window ends in >= eos_sil s of non-speech while words are pending. Between steps it only computes frame
    energies. step(audio, t, last) is called every `poll` seconds of audio.

    An endpoint step finalises every pending word, so it fires once per pause: nothing is pending again until speech
    resumes."""

    def __init__(self, policy: LocalAgreement, hop: float):
        self.policy, self.hop = policy, int(hop * SR)
        self.reset()

    def reset(self):
        self.t_last = 0

    def step(self, audio, t, last=False):
        p = self.policy
        due = last or t - self.t_last >= self.hop
        endpoint = not due and bool(p.partial) and p.at_endpoint(audio[p.cut:t])
        if not (due or endpoint):
            return p.display()
        self.t_last = t
        return p.step(audio, t, last)


@dataclass
class Tick:
    t: float         # audio seen (s)
    compute: float   # device seconds spent in this step
    emit: float      # when the step's output is available (s), with queueing
    final: list
    partial: list


def simulate(step, audio: np.ndarray, poll: float, sync) -> list[Tick]:
    """Run step(audio, t, last) every `poll` s of audio in simulated real time. A step's output is available at
    max(t, previous output) + its measured compute time, so a slow device queues as it would live."""
    n, h = len(audio), int(poll * SR)
    times = list(range(h, n, h)) + [n]
    ticks, prev = [], 0.0
    for i, t in enumerate(times):
        sync(); t0 = time.perf_counter()
        final, partial = step(audio, t, i == len(times) - 1)
        sync(); dt = time.perf_counter() - t0
        prev = max(t / SR, prev) + dt
        ticks.append(Tick(t=t / SR, compute=dt, emit=prev, final=list(final), partial=list(partial)))
    return ticks
