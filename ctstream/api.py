"""Public API.

    import ctstream

    model = ctstream.load()                          # auto: CUDA (fp16 + CUDA Graphs) | MLX (Apple silicon) | CPU
    with model.stream(language="pl") as stream:
        for samples in microphone():                 # 16 kHz mono, any packet size
            update = stream.feed(samples)
            print(update.new, end="")                # text that just became final; final text only grows
    print(stream.update.final)                       # everything, the last words included

    ctstream.transcribe("talk.wav", language="en")   # a whole recording

Streaming policy: LocalAgreement-2 over a re-encoded sliding window, the committed tokens forced as the decoder
prefix (after whisper_streaming, Machacek et al. 2023), plus an endpoint commit on trailing silence.
"""
from __future__ import annotations

import math
import os
import platform
from dataclasses import dataclass, fields
from typing import Literal

import numpy as np

from .model import SR as SAMPLE_RATE
from .stream import EventTicks, LocalAgreement

__all__ = ["LANGUAGES", "SAMPLE_RATE", "Model", "Stream", "StreamConfig", "Update", "load", "transcribe"]

# The model's 14 languages, minus Chinese and Japanese: the streaming policy commits whole words, and those two are
# written without spaces between words.
LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ko", "nl", "pl", "pt", "vi")
_UNSPACED = ("ja", "zh")

Device = Literal["auto", "cuda", "mlx", "cpu"]
Audio = "str | os.PathLike | np.ndarray"

_MAX_SINGLE_PASS = 35.5  # seconds (the decoder attends to at most 36 s); longer audio goes through the streaming policy
_MAX_WINDOW = 24.0       # the decoder's static cross-attention covers 36 s; the window plus its fallback margin fits


@dataclass(frozen=True, kw_only=True)
class StreamConfig:
    """How a stream trades latency, accuracy and compute. The defaults are the evaluated configuration.

    hop: seconds of new audio between full decoding steps.
    poll: seconds between endpoint checks (cheap: frame energies only).
    window: longest audio window re-decoded at each step, in seconds.
    keep: seconds of context kept when the window is trimmed.
    agreement: consecutive hypotheses that must agree before words become final.
    endpoint_silence: seconds of trailing silence that finalise all pending words; 0 turns endpointing off.
    """
    hop: float = 1.0
    poll: float = 0.1
    window: float = 20.0
    keep: float = 6.0
    agreement: int = 2
    endpoint_silence: float = 0.6

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            kind = int if f.name == "agreement" else (int, float)
            if isinstance(v, bool) or not isinstance(v, kind) or not math.isfinite(v):
                want = "an integer" if f.name == "agreement" else "a finite number of seconds"
                raise TypeError(f"{f.name} must be {want}, got {v!r}")
        if not 0 < self.hop <= 5:
            raise ValueError(f"hop must be in (0, 5] seconds, got {self.hop}")
        if not 0 < self.poll <= self.hop:
            raise ValueError(f"poll must be in (0, hop={self.hop}] seconds, got {self.poll}")
        if self.keep <= 0:
            raise ValueError(f"keep must be positive, got {self.keep}")
        if not self.keep < self.window <= _MAX_WINDOW:
            raise ValueError(f"window must be in (keep={self.keep}, {_MAX_WINDOW}] seconds, got {self.window}")
        if self.agreement < 2:
            raise ValueError(f"agreement must be at least 2, got {self.agreement}")
        if self.endpoint_silence < 0:
            raise ValueError(f"endpoint_silence must be >= 0 (0 = off), got {self.endpoint_silence}")


@dataclass(frozen=True)
class Update:
    """The state of a stream after a call to feed() or close().

    final: all text committed so far. It only ever grows: each final starts with the previous one.
    partial: the current guess for the words after it, separator included; it may still change.
    new: what this call added to `final`, separator included ("" if nothing). The `new` of every update, joined,
        is `final`: print(update.new, end="") writes the transcript as it settles.
    """
    final: str
    partial: str
    new: str

    @property
    def text(self) -> str:
        """final + partial: what a live caption shows."""
        return self.final + self.partial


class Model:
    """Model weights loaded on one device. Create with ctstream.load(); reuse it for any number of streams.
    Not thread-safe: use one Model per thread."""

    def __init__(self, core, features, processor, device: str):
        self._core, self._features, self._processor = core, features, processor
        self._device = device

    @property
    def device(self) -> str:
        """Where the model runs: "cuda", "mlx" or "cpu"."""
        return self._device

    def __repr__(self):
        return f"<ctstream.Model device={self.device!r}>"

    def stream(self, language: str, *, config: StreamConfig | None = None) -> Stream:
        """Open a stream for live audio in `language` (an ISO 639-1 code from ctstream.LANGUAGES)."""
        return Stream(self, _check_language(language), config or StreamConfig())

    def transcribe(self, audio: Audio, language: str) -> str:
        """Transcribe a whole recording: a path, or 16 kHz mono samples. Up to 35 s is decoded in one pass;
        longer audio goes through the streaming policy with the default configuration."""
        import torch
        language = _check_language(language)
        x = _load_audio(audio) if isinstance(audio, (str, os.PathLike)) else _as_samples(audio)
        if len(x) > _MAX_SINGLE_PASS * SAMPLE_RATE:
            stream = self.stream(language)
            stream.feed(x)
            return stream.close().final
        core, tok = self._core, self._processor.tokenizer
        ids = core.decode(core.encode(self._features(torch.from_numpy(x))), core.prompt_ids(tok, language))
        return tok.decode(ids, skip_special_tokens=True).strip()


class Stream:
    """One live audio stream. Feed it audio as it arrives; close it at the end. Use Model.stream() to create one."""

    def __init__(self, model: Model, language: str, config: StreamConfig):
        self.language, self.config = language, config
        self._ticks = make_policy(model, language, config)
        self._policy = self._ticks.policy
        self._poll = round(config.poll * SAMPLE_RATE)
        self._buffer = np.zeros(0, np.float32)
        self._offset = 0     # absolute sample index of _buffer[0]
        self._received = 0   # absolute samples received
        self._decoded = 0    # absolute samples covered by the last step
        self._final, self._text = "", ""   # committed text; committed text followed by the partial guess
        self._last = Update(final="", partial="", new="")
        self._closed = False
        self._policy.reset(0)
        self._ticks.reset()

    def __repr__(self):
        state = "closed" if self._closed else f"{self._received / SAMPLE_RATE:.1f} s"
        return f"<ctstream.Stream language={self.language!r} {state}>"

    def __enter__(self) -> Stream:
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def update(self) -> Update:
        """The latest Update. After close() (or the end of a `with` block): the complete transcript."""
        return self._last

    def feed(self, samples: np.ndarray) -> Update:
        """Add 16 kHz mono audio (float in [-1, 1] or int16) of any length. Checks for an endpoint every
        `config.poll` s of audio and decodes every `config.hop` s and at each endpoint."""
        if self._closed:
            raise RuntimeError("this stream is closed; open a new one with model.stream()")
        x = _as_samples(samples)
        self._buffer = np.concatenate([self._buffer, x])
        self._received += len(x)
        before = self._final
        while self._received - self._decoded >= self._poll:
            self._step(self._decoded + self._poll, last=False)
        return self._update(before)

    def close(self) -> Update:
        """Finalise everything heard so far and return the complete transcript. The stream accepts no more audio
        afterwards; closing it again returns the same Update."""
        if self._closed:
            return self._last
        before = self._final
        if self._received > self._decoded or self._text != self._final:
            self._step(self._received, last=True)
        self._final = self._text
        self._closed = True
        self._buffer = np.zeros(0, np.float32)
        return self._update(before)

    def _update(self, before: str) -> Update:
        self._last = Update(final=self._final, partial=self._text[len(self._final):], new=self._final[len(before):])
        return self._last

    def _step(self, t: int, last: bool):
        # the policy indexes audio by absolute sample position; hand it the buffer shifted by the dropped prefix
        policy, ticks, offset = self._policy, self._ticks, self._offset
        policy.cut -= offset; ticks.t_last -= offset
        try:
            ticks.step(self._buffer, t - offset, last=last)
        finally:
            policy.cut += offset; ticks.t_last += offset
        self._final, self._text = policy.transcript()
        self._decoded = t
        unused = policy.cut - offset  # audio before the window start is never read again
        if unused > 30 * SAMPLE_RATE:
            self._buffer = self._buffer[unused:]
            self._offset += unused


def make_policy(model: Model, language: str, config: StreamConfig) -> EventTicks:
    """The streaming policy a Stream runs, as step(audio, t, last) for ctstream.stream.simulate. Not public API:
    evaluation scripts and tests build it here so that their numbers are those of the live API."""
    return EventTicks(LocalAgreement(model._core, model._features, model._processor, language, max_win=config.window,
                                     keep=config.keep, agree=config.agreement, eos_sil=config.endpoint_silence),
                      config.hop)


def load(device: Device = "auto", *, quantize: Literal[8, 4] | None = None) -> Model:
    """Load the model. device: "auto", "cuda" (fp16 + CUDA Graphs), "mlx" (Apple silicon, fp16) or "cpu" (fp32).
    quantize: 8 or 4 bits for the MLX decoder. Faster (README, Results); experimental: its accuracy is not measured."""
    import torch

    from .model import load as load_core
    device = _pick_device(device)
    if quantize not in (None, 8, 4):
        raise ValueError(f"quantize must be None, 8 or 4, got {quantize!r}")
    if quantize and device != "mlx":
        raise ValueError(f"quantize is only available on the mlx device; this model loads on {device!r}")
    if device == "mlx":
        import mlx.core as mx

        from .mlx_model import MLXCore
        core, features, processor = load_core("cpu", graph=False)
        core = MLXCore(core, dtype=mx.float16, qbits=quantize or 0)
    elif device == "cuda":
        core, features, processor = load_core("cuda", torch.float16)
    else:
        core, features, processor = load_core("cpu", torch.float32)
    return Model(core, features, processor, device)


def transcribe(audio: Audio, language: str, *, device: Device = "auto") -> str:
    """Load the model and transcribe one recording (a path or 16 kHz mono samples). To transcribe several, load()
    once and call Model.transcribe()."""
    return load(device).transcribe(audio, language)


def _pick_device(device: str) -> str:
    if device not in ("auto", "cuda", "mlx", "cpu"):
        raise ValueError(f"device must be 'auto', 'cuda', 'mlx' or 'cpu', got {device!r}")
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' but PyTorch sees no CUDA GPU; use device='auto', or a CUDA build of PyTorch")
    if device == "mlx" and not _has_mlx():
        raise RuntimeError('device=\'mlx\' needs Apple silicon and the mlx extra: pip install "ctstream[mlx]"')
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mlx" if _has_mlx() else "cpu"


def _has_mlx() -> bool:
    if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        return False
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False


def _check_language(language: str) -> str:
    if language in LANGUAGES:
        return language
    if language in _UNSPACED:
        raise ValueError(f"language {language!r} is written without spaces between words, and streaming finalises "
                         "whole words; it is not supported (see Limitations in the README)")
    base = str(language).split("-")[0].split("_")[0].lower()
    if base in LANGUAGES:
        raise ValueError(f"language {language!r} is not a code ctstream knows; did you mean {base!r}?")
    raise ValueError(f"language {language!r} is not supported; supported: {', '.join(LANGUAGES)}")


def _as_samples(samples) -> np.ndarray:
    """Parse caller audio once, at the boundary: mono float32 in [-1, 1]."""
    if not isinstance(samples, np.ndarray):
        if isinstance(samples, (bytes, bytearray, memoryview)):
            raise TypeError("expected an array of audio samples, got bytes; for raw 16-bit PCM pass "
                            "np.frombuffer(data, np.int16)")
        if isinstance(samples, (str, os.PathLike)):
            raise TypeError("expected an array of audio samples, got a path (use Model.transcribe for files)")
        samples = np.asarray(samples)
    if samples.ndim == 2 and samples.shape[1] == 1:
        samples = samples[:, 0]
    if samples.ndim != 1:
        raise ValueError(f"expected mono audio (n,) or (n, 1), got shape {samples.shape}; mix down channels first")
    if samples.dtype == np.int16:
        return samples.astype(np.float32) / 32768.0
    if np.issubdtype(samples.dtype, np.integer):
        bits = 8 * samples.dtype.itemsize
        raise TypeError(f"expected float or int16 samples, got {samples.dtype}; scale them first, e.g. "
                        f"x.astype(np.float32) / 2**{bits - 1}")
    if not np.issubdtype(samples.dtype, np.floating):
        raise TypeError(f"expected float or int16 samples, got {samples.dtype}")
    x = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("audio samples must be finite; got NaN or infinity")
    return x


def _load_audio(path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(os.fspath(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SAMPLE_RATE).numpy()
    return x
