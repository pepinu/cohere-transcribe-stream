# ctstream

**Real-time streaming speech recognition with Cohere Transcribe 2 nano, on NVIDIA GPUs and Apple silicon.**

[![CI](https://github.com/pepinu/cohere-transcribe-stream/actions/workflows/ci.yml/badge.svg)](https://github.com/pepinu/cohere-transcribe-stream/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

`ctstream` turns [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
an offline speech recognition model, into live captions: feed it audio as it arrives and get back text that is final
(it only grows, by appending) plus a partial guess for the words still being spoken. It ships fast backends for CUDA
(fp16 with CUDA Graphs) and Apple silicon (MLX), and its accuracy and latency numbers come with 95 % confidence
intervals.

> **Unofficial.** Not affiliated with or endorsed by Cohere. See [ATTRIBUTION.md](ATTRIBUTION.md).

```python
import ctstream

model = ctstream.load()                                  # CUDA, Apple silicon (MLX) or CPU: picked for you
with model.stream(language="en") as stream:
    for samples in microphone():                         # 16 kHz mono, any packet size
        update = stream.feed(samples)
        print(update.new, end="", flush=True)            # text that just became final
```

## Contents

- [Install](#install) · [Quickstart](#quickstart) · [API](#api) · [Live microphone](#live-microphone)
- [Results](#results) · [How it works](#how-it-works) · [Limitations](#limitations) · [Reproduce](#reproduce)
- [Contributing](#contributing) · [License and attribution](#license-and-attribution)

## Install

```bash
pip install ctstream
pip install "ctstream[mlx]"     # Apple silicon
pip install "ctstream[mic]"     # live microphone demo; on Linux also: apt install libportaudio2
```

Python 3.11+, PyTorch 2.4+, `transformers` 5.27+. The weights (0.9 GB) download from the Hugging Face Hub on first
use. CUDA needs an NVIDIA GPU with fp16 support; MLX needs an M-series Mac.

## Quickstart

No install: [examples/colab.ipynb](examples/colab.ipynb) runs on a free Colab GPU: it records a few seconds from
your browser microphone and streams that recording through the model.

Transcribe a file:

```python
import ctstream

print(ctstream.transcribe("meeting.wav", language="en"))
```

Stream a recording as if it were live ([examples/stream_file.py](examples/stream_file.py)):

```python
import soundfile as sf
import ctstream

audio, _ = sf.read("meeting.wav", dtype="float32")      # 16 kHz mono
model = ctstream.load()

with model.stream(language="en") as stream:
    for start in range(0, len(audio), 1600):              # 100 ms packets, like a sound card
        update = stream.feed(audio[start:start + 1600])
        if update.new:
            print(update.new, end="", flush=True)
    update = stream.close()                               # finalise the last words
print(update.new)
```

## API

| | |
|---|---|
| `ctstream.load(device="auto", *, quantize=None) -> Model` | Load the weights once. `device`: `"auto"`, `"cuda"`, `"mlx"`, `"cpu"`. `quantize`: `8` or `4` bits for the MLX decoder. |
| `Model.stream(language, *, config=None) -> Stream` | Open a live stream. `language` is an ISO 639-1 code from `ctstream.LANGUAGES`. |
| `Stream.feed(samples) -> Update` | Add audio: 16 kHz mono, `float32` in [-1, 1] or `int16`, any length. |
| `Stream.close() -> Update` | Finalise everything heard and return the complete transcript (again, if called twice). A `Stream` is also a context manager that closes itself; afterwards `stream.update` holds the complete transcript. |
| `Update.final` / `.partial` / `.new` / `.text` | All final text (only grows) / the current guess after it (may change) / what this call added to `final` / `final + partial`, for display. Separators are included, so the `new` of every update, joined, is `final`. |
| `Model.transcribe(audio, language) -> str` | A whole recording, path or samples. Up to 35 s in one pass; longer audio streams internally. |
| `ctstream.transcribe(audio, language, *, device="auto") -> str` | One-off convenience: load, transcribe. |
| `ctstream.StreamConfig(...)` | Latency and accuracy knobs, validated on construction. The defaults are the evaluated configuration. |

```python
config = ctstream.StreamConfig(
    hop=1.0,               # seconds of new audio between full decoding steps
    poll=0.1,              # seconds between end-of-speech checks (cheap: frame energies)
    window=20.0,           # longest window re-decoded per step
    keep=6.0,              # context kept when the window is trimmed
    agreement=2,           # consecutive hypotheses that must agree before words become final
    endpoint_silence=0.6,  # trailing silence that finalises all pending words; 0 turns it off
)
stream = model.stream(language="pl", config=config)
```

Errors are raised where they are caused: an unknown language, a bad config value or stereo audio fails on the call
that passes it, with a message that says what is accepted. A `Model` is not thread-safe; use one per thread and
any number of streams per model, one after another.

Supported languages (`ctstream.LANGUAGES`): Arabic, German, Greek, English, Spanish, French, Italian, Korean, Dutch,
Polish, Portuguese, Vietnamese.

## Live microphone

```bash
ctstream-mic --language en            # final text in normal colour, the partial in grey; Ctrl+C to stop
ctstream-mic --language pl --device cpu --input "MacBook Pro Microphone"
```

## Results

All numbers are on the test splits, run once with the default `StreamConfig`; brackets are 95 % bootstrap
confidence intervals. Method, data and metric definitions: [docs/REPORT.md](docs/REPORT.md).

### Streaming

What streaming costs, against the same model transcribing each whole recording in one pass:

- **Δ WER, paired**: streaming WER minus offline WER on the same utterances. For the ~90 s streams, offline is each
  utterance transcribed on its own, the transcripts joined.
- **End of speech to final**: from the end of the last spoken word to the moment it is final on screen. This is what
  a user waits for after they stop talking.
- **Erased / char**: characters of partial text the display takes back, per character of final text. Final text is
  never taken back.
- **RTF**: compute time per second of audio; the device keeps up with live audio while it is well below 1.

NVIDIA RTX 3090 (`cuda`):

| set | streams | WER offline | WER streaming | Δ WER, paired | end of speech to final, p50 / p95 s | erased / char | RTF |
|---|---|---|---|---|---|---|---|
| FLEURS pl | 758 | 5.76 [5.24, 6.30] | 6.19 [5.66, 6.75] | 0.43 [0.19, 0.67] | 0.71 [0.70, 0.72] / 1.81 [1.69, 2.02] | 0.29 | 0.028 |
| FLEURS en | 647 | 3.98 [3.53, 4.40] | 4.49 [4.01, 4.95] | 0.51 [0.32, 0.72] | 0.58 [0.58, 0.60] / 1.30 [1.24, 1.38] | 0.23 | 0.024 |
| LibriSpeech test-clean | 2620 | 1.61 [1.47, 1.75] | 1.77 [1.62, 1.92] | 0.16 [0.10, 0.22] | 0.66 [0.66, 0.66] / 0.98 [0.96, 0.98] | 0.16 | 0.025 |
| LibriSpeech test-other | 2939 | 3.27 [3.06, 3.47] | 3.75 [3.52, 3.99] | 0.48 [0.38, 0.60] | 0.68 [0.68, 0.68] / 1.08 [1.06, 1.12] | 0.22 | 0.024 |
| FLEURS pl, ~90 s streams | 30 | 5.84 [4.90, 6.92] | 6.04 [5.17, 7.09] | 0.20 [-0.38, 0.83] | 0.75 [0.71, 0.77] / 1.71 [1.44, 2.36] | 0.21 | 0.037 |
| FLEURS en, ~90 s streams | 30 | 3.78 [3.26, 4.37] | 4.37 [3.67, 5.18] | 0.59 [0.21, 1.03] | 0.60 [0.58, 0.62] / 1.54 [1.42, 1.70] | 0.15 | 0.031 |
| LibriSpeech test-clean, ~90 s streams | 30 | 1.97 [1.24, 2.87] | 1.97 [1.26, 2.84] | 0.00 [-0.23, 0.21] | 0.67 [0.65, 0.70] / 2.71 [2.58, 2.91] | 0.13 | 0.034 |
| LibriSpeech test-other, ~90 s streams | 30 | 3.00 [2.28, 3.84] | 2.77 [2.06, 3.59] | -0.24 [-0.48, 0.03] | 0.69 [0.64, 0.74] / 2.78 [2.62, 2.94] | 0.13 | 0.033 |

Apple M1, Mac mini, 16 GB (`mlx`):

| set | streams | WER offline | WER streaming | Δ WER, paired | end of speech to final, p50 / p95 s | erased / char | RTF |
|---|---|---|---|---|---|---|---|
| FLEURS pl | 758 | 5.78 [5.26, 6.33] | 6.19 [5.66, 6.75] | 0.41 [0.17, 0.66] | 0.95 [0.92, 0.97] / 2.02 [1.89, 2.30] | 0.29 | 0.183 |
| FLEURS en | 647 | 3.98 [3.53, 4.40] | 4.49 [4.01, 4.95] | 0.51 [0.32, 0.72] | 0.76 [0.74, 0.78] / 1.56 [1.48, 1.65] | 0.23 | 0.175 |
| FLEURS pl, ~90 s streams | 30 | 5.88 [4.91, 6.99] | 6.04 [5.17, 7.09] | 0.16 [-0.44, 0.80] | 1.22 [1.13, 1.33] / 2.47 [2.14, 2.70] | 0.21 | 0.394 |
| FLEURS en, ~90 s streams | 30 | 3.78 [3.26, 4.37] | 4.37 [3.67, 5.18] | 0.59 [0.21, 1.03] | 0.92 [0.88, 0.97] / 2.25 [1.87, 2.81] | 0.15 | 0.378 |

The first word appears 0.1-0.6 s after speech starts (median). On the ~90 s streams the window was trimmed at a word
end every time it grew past 20 s; the fallback hard cut never fired. In the LibriSpeech long streams one utterance
often follows the next without a pause, so endpointing cannot fire and the last word of an utterance waits for
agreement instead (p95 2.7 s).

### Speed

Offline, one recording at a time. Every runner scores the same WER within its confidence interval
(ctstream: FLEURS pl 5.76, FLEURS en 3.98, LibriSpeech test-clean 1.61, test-other 3.27), so the table shows speed
as RTFx, seconds of audio per second of wall time; higher is faster.

| set | RTX 3090: ctstream | RTX 3090: transformers | M1: ctstream | M1: mlx-audio 0.6.9 |
|---|---|---|---|---|
| FLEURS pl | **134** | 18 | **23** | 19 |
| FLEURS en | **180** | 27 | 23 | **32** |
| LibriSpeech test-clean | **161** | 22 | 23 | **27** |
| LibriSpeech test-other | **156** | 23 | 19 | **29** |

`transformers` 5.27 runs fp16 on the same GPU with its documented `generate` API. On a CUDA GPU ctstream is 6.7-7.5x
faster. On Apple silicon it is slower than mlx-audio on three of the four sets (19-23 against 27-32x real time).

One streaming step (encode the 20 s window, decode it with the finalised words as a forced prefix) takes a median
0.072 s on the RTX 3090. Transcribing the same window from scratch (features, encoder, full decode) takes 0.126 s
with ctstream's CUDA path and 1.03 s with `transformers`. On the M1 a step takes
0.47 s in fp16 and 0.29 s with the 8-bit decoder (`quantize=8`). Reproduce with `scripts/bench_step.py`.

Not measured here: vLLM, and [cohere-metal](https://github.com/BradleyFarquharson/cohere-metal), an offline Swift
and Metal port that reports 397x real time on LibriSpeech test-clean on an M5 Pro.

## How it works

The model is offline: it hears a whole utterance and then writes its transcript. `ctstream` makes it live by
re-transcribing a sliding window of recent audio every second and only finalising the words that two consecutive
transcripts agree on (LocalAgreement-2, after [whisper_streaming](https://github.com/ufal/whisper_streaming),
Macháček et al. 2023). Finalised words are forced back into the decoder as a prefix, so later steps continue the text
instead of rewriting it. When the window grows past 20 s it is cut at the end of a finalised word, which the model's
own alignment head locates; when the speaker pauses for 0.6 s, everything pending is finalised at once (endpointing),
so the end of a sentence does not wait for the next step.

The backends make each step cheap: CUDA runs the encoder and every decoder step as captured CUDA Graphs in fp16; MLX
runs the full model natively on Apple silicon. The test suite checks the PyTorch core against `transformers`,
and both backends against the core.

The full method, the metric definitions and the validation runs the defaults were chosen on are in
[docs/REPORT.md](docs/REPORT.md). The raw per-utterance results are in `runs/`
(validation on the M3 Pro), `runs/3090` and `runs/m1`.

### Project layout

```
ctstream/
  api.py         public API: load, Model, Stream, StreamConfig, Update, transcribe
  stream.py      the streaming policy (LocalAgreement, EventTicks) and the real-time simulator; no I/O, no device code
  model.py       PyTorch inference core: log-mel features, encoder, greedy decoder with a static KV cache
  cuda_graph.py  CUDA Graphs for the encoder and the decoder step (cuda device)
  mlx_model.py   the same core in MLX (Apple silicon)
  metrics.py     WER/CER, bootstrap confidence intervals, word latency and flicker of a stream
  mic.py         the ctstream-mic command
scripts/         data preparation, evaluation and benchmarks behind every number in this README
tests/           unit tests (no weights) and end-to-end tests (marked `model`)
```

Dependencies point one way: `api` builds a core (`model`, with `cuda_graph` on CUDA, or `mlx_model`) and hands it to
`stream`. The policy talks to the core only through `encode`, `decode` and `prompt_ids`, plus a feature function and
the tokenizer, so the unit tests drive it with a scripted core and no weights ([tests/test_policy.py](tests/test_policy.py)).

## Limitations

- **Chinese and Japanese are not supported for streaming.** The policy finalises whole words, and those languages
  are written without spaces. Use `transformers` directly for offline transcription in those two languages.
- **Streaming costs a little accuracy.** See the paired WER difference in the tables: words finalised before the
  sentence ends cannot be corrected by context that arrives later.
- **One speaker stream at a time per `Model`.** Steps run on the calling thread; there is no batching across streams.
- **The end of a sentence is fast only after a pause.** Without at least `endpoint_silence` of quiet, pending words
  wait for agreement at the next steps (1.5-2.2 s at the median).
- **Endpointing is energy-based.** In loud, continuous background noise it rarely fires, and pending words wait for
  agreement at later steps instead.

## Reproduce

```bash
pip install -e ".[eval]"                                   # add ",mlx" on Apple silicon
python scripts/prepare_data.py                             # FLEURS pl/en, LibriSpeech clean/other (dev and test)
for s in fleurs_pl fleurs_en ls_clean ls_other; do
  python scripts/build_long.py $s                          # 90 s streams of consecutive utterances
  python scripts/eval_offline.py $s                        # offline: WER and speed
  python scripts/eval_offline.py $s --transformers         # the transformers baseline (CUDA table)
  python scripts/eval_stream.py $s                         # streaming: accuracy, latency, flicker, compute
  python scripts/eval_stream.py long_$s
done
python scripts/bench_step.py --transformers                # time one decoding step against transformers
python scripts/report_tables.py                            # every table, from runs/ and the folders in it
```

The mlx-audio baseline needs its own venv, because mlx-audio pins its own dependencies:

```bash
python -m venv .venv-mlxaudio && .venv-mlxaudio/bin/pip install "mlx-audio==0.6.9"
.venv-mlxaudio/bin/python scripts/bench_mlxaudio.py fleurs_pl   # likewise for the other sets
```

The tables above were made from the results in `runs/3090` and `runs/m1`
(`python scripts/report_tables.py cuda --runs runs/3090`, `mlx --runs runs/m1`, `--speed --runs ...`).

Defaults were tuned on the validation splits only; the test splits were run once, for the tables above.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). `pytest -m "not model"` runs without weights; `pytest` runs the end-to-end
checks.

## License and attribution

Code: [Apache-2.0](LICENSE), the same license as the model. Model weights: Apache-2.0, by Cohere Labs, downloaded
from the Hugging Face Hub and not redistributed here. Streaming policy after whisper_streaming by
Macháček, Dabre and Bojar (2023). Evaluation data: FLEURS and LibriSpeech, CC BY 4.0. Details in
[ATTRIBUTION.md](ATTRIBUTION.md).

If you use `ctstream` in research, please also cite the policy it builds on:

```bibtex
@inproceedings{machacek-etal-2023-turning,
  title     = {Turning Whisper into Real-Time Transcription System},
  author    = {Mach{\'a}{\v{c}}ek, Dominik and Dabre, Raj and Bojar, Ond{\v{r}}ej},
  booktitle = {Proceedings of the 13th International Joint Conference on Natural Language Processing and the
               3rd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics:
               System Demonstrations},
  year      = {2023},
  url       = {https://aclanthology.org/2023.ijcnlp-demo.3/}
}
```
