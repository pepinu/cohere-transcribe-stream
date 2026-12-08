# ctstream: method and evaluation

This report describes how `ctstream` streams an offline speech recognition model, how every number in the README was
measured, and what the measurements show. All numbers come from the scripts in `scripts/`, run on the hardware
named next to them; the raw per-utterance outputs are reproducible with the commands at the end.

## 1. The model

`CohereLabs/cohere-transcribe-2.0-nano` is an encoder-decoder recognizer: a 24-layer FastConformer encoder over
128-bin log-mel features (8x subsampling, one encoder frame per 80 ms), a 4-layer Transformer decoder, and an
alignment head that gives per-frame token posteriors (used for word timestamps). The decoder attends to at most 450
encoder frames (36 s). Features are normalized per utterance. The decoder is prompted with the language and a
transcript-style tag; `ctstream` always uses the verbatim style.

The model is trained on whole utterances. It has no streaming mode: it expects to hear the end of what it
transcribes.

## 2. Streaming policy

`ctstream/stream.py`, configured by `ctstream.StreamConfig`.

**Re-decode a window.** Every `hop` seconds of new audio (1.0 s), the policy encodes the window from `cut` (the
window start) to now, and decodes it greedily with the words already finalised inside the window forced as the
decoder prefix. Forcing keeps each new hypothesis consistent with the text already shown.

**Finalise what two hypotheses agree on (LocalAgreement-2).** A word becomes final when the last `agreement` (2)
hypotheses share it as part of their common prefix (after Macháček et al., 2023). The last agreed word is held back
if it could still grow (the next token might continue it without a word boundary), unless a later word follows it in
every hypothesis or all hypotheses are identical.

**Trim the window at a word end.** When the window exceeds `window` (20 s), the policy runs the alignment head on the
window and cuts after a finalised word, keeping at least `keep` (6 s) of audio, preferring the widest pause; the cut
falls in the middle of that pause. Finalised words before the cut leave the forced prefix. If no finalised word lies in the window, its start moves to `keep` seconds before now and the
unfinalised audio before that is dropped; if words are there but none can be placed, the window keeps growing; a hard cut at 30 s (the decoder's 36 s limit minus a margin) finalises the hypothesis
and restarts the window, as a fallback. On every evaluation set below the fallback never fired.

**Endpointing.** Between full steps the policy checks the window's trailing audio every `poll` seconds (0.1 s) with
frame energies only (30 ms frames, speech = 12 dB above the window's 10th-percentile energy). Once the window ends in
`endpoint_silence` seconds (0.6 s) of non-speech while words are pending, a full step runs at once and finalises
everything pending. It fires once per pause.

## 3. Backends

| device | encoder | decoder | checked against |
|---|---|---|---|
| `cuda` | fp16, CUDA Graphs per 64-frame length bucket | fp16, one CUDA Graph per decoding step, static KV cache | the PyTorch core |
| `mlx` | fp16, MLX | fp16 (optional 8/4-bit weights), static KV cache | the PyTorch core |
| `cpu` | fp32, PyTorch (the core) | fp32, PyTorch (the core) | `transformers` |

The test suite (`tests/test_backends.py`) checks, on a bundled FLEURS clip, that the fp32 core matches `transformers`
(features, encoder output, transcript), and that the CUDA and MLX backends match the core (encoder output within
fp16 tolerance, identical transcript). `tests/test_stream.py::test_stream_runs_the_evaluated_policy`
checks that the live API (`Stream.feed` with irregular packets) produces exactly what the evaluation simulator
produces, so the numbers below are the numbers of the API.

## 4. Evaluation

### Data

| set | split | utterances | hours | use |
|---|---|---|---|---|
| FLEURS pl, en | validation | 338, 394 | 0.84, 1.05 | tuning |
| LibriSpeech dev-other | validation | 2864 | 5.12 | one run on the 3090: first 800 utterances, endpoint silence 0.4 s |
| FLEURS pl, en | test | 758, 647 | 2.05, 1.77 | final numbers |
| LibriSpeech test-clean, test-other | test | 2620, 2939 | 5.40, 5.34 | final numbers |
| long streams | test | 30 per set | 0.74-0.80 per set | final numbers |

Long streams (`scripts/build_long.py`) concatenate consecutive utterances to about 90 s (same LibriSpeech chapter;
FLEURS in file order), so the policy has to trim its window many times. The defaults were chosen on the validation
splits; the test splits were run once, with the defaults, for the tables in the README.

### Simulated real time

`scripts/eval_stream.py` feeds each recording through the policy in steps of `poll` seconds of audio and measures
each step's compute on the device. A step's output becomes visible at `max(t, previous output) + compute`, where `t`
is the audio time the step covers: a slow device queues exactly as it would live. Each stream gets 3 s of low noise
(-80 dBFS) appended, so that the end of the file does not hide the latency of the last words.

### Metrics

- **WER** after Whisper's text normalizers (English normalizer for English, basic normalizer otherwise), keeping the
  text inside brackets (FLEURS puts spoken words in parentheses). Corpus WER = total errors / total reference words.
- **Δ WER** = streaming WER - offline WER on the same utterances, where offline is the same model on the whole
  utterance in one pass. Its confidence interval is a paired bootstrap over utterances.
- **Latency** is measured per word against the word's end time in the offline transcript (from the alignment head).
  The streaming and offline transcripts are aligned word by word; only matched words count.
  - *endpoint*: for the last word of each utterance, the time from the end of the word to when it is final. This
    is what a user waits for after they stop talking.
  - *final*: the same for every word.
  - *stable*: when the word reached its final form on screen, partial or final.
  - *first*: the time from the start of speech to the first displayed word.
- **Erased per character**: characters removed from the displayed text over the stream (partial text that changed),
  divided by the length of the final transcript. 0 means the display only ever appended.
- **RTF**: device compute / audio duration (lower is better). **RTFx** for offline: audio / wall time.
- All intervals are 95 % bootstrap intervals with streams (or utterances) as the resampling unit, 1000-2000
  resamples, fixed seed.

## 5. Results

Every table is generated by `scripts/report_tables.py` from the per-utterance outputs in `runs/`. Test splits,
default `StreamConfig`, one run each.

### 5.1 Streaming on an NVIDIA RTX 3090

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

| set | final p50 / p95 s | stable p50 / p95 s | end of speech p50 / p95 s | first word p50 s | CER offline / streaming | trim fails | hard cuts |
|---|---|---|---|---|---|---|---|
| FLEURS pl | 1.67 [1.67, 1.68] / 2.71 [2.61, 2.80] | 0.58 [0.56, 0.59] / 1.73 [1.68, 1.80] | 0.71 [0.70, 0.72] / 1.81 [1.69, 2.02] | 0.13 [0.06, 0.13] | 2.12 [1.84, 2.42] / 2.34 [2.03, 2.67] | 0 | 0 |
| FLEURS en | 1.62 [1.61, 1.63] / 2.51 [2.44, 2.63] | 0.58 [0.58, 0.58] / 1.38 [1.31, 1.47] | 0.58 [0.58, 0.60] / 1.30 [1.24, 1.38] | 0.30 [0.30, 0.30] | 1.74 [1.51, 1.97] / 1.98 [1.74, 2.23] | 0 | 0 |
| LibriSpeech test-clean | 1.55 [1.55, 1.57] / 2.34 [2.31, 2.36] | 0.58 [0.58, 0.58] / 1.21 [1.19, 1.22] | 0.66 [0.66, 0.66] / 0.98 [0.96, 0.98] | 0.62 [0.62, 0.62] | 0.51 [0.45, 0.57] / 0.56 [0.51, 0.62] | 0 | 0 |
| LibriSpeech test-other | 1.55 [1.55, 1.56] / 2.47 [2.43, 2.51] | 0.59 [0.58, 0.59] / 1.31 [1.30, 1.35] | 0.68 [0.68, 0.68] / 1.08 [1.06, 1.12] | 0.62 [0.54, 0.62] | 1.36 [1.26, 1.46] / 1.59 [1.48, 1.71] | 0 | 0 |
| FLEURS pl, ~90 s streams | 1.76 [1.75, 1.78] / 3.04 [2.96, 3.12] | 0.60 [0.59, 0.62] / 1.75 [1.63, 1.88] | 0.75 [0.71, 0.77] / 1.71 [1.44, 2.36] | 0.14 [0.06, 0.26] | 2.09 [1.62, 2.64] / 1.91 [1.51, 2.37] | 0 | 0 |
| FLEURS en, ~90 s streams | 1.66 [1.65, 1.67] / 2.81 [2.73, 2.89] | 0.61 [0.60, 0.63] / 1.53 [1.45, 1.64] | 0.60 [0.58, 0.62] / 1.54 [1.42, 1.70] | 0.46 [0.30, 0.54] | 1.54 [1.26, 1.86] / 1.83 [1.49, 2.20] | 0 | 0 |
| LibriSpeech test-clean, ~90 s streams | 1.64 [1.60, 1.67] / 2.74 [2.65, 2.85] | 0.57 [0.55, 0.59] / 1.18 [1.15, 1.22] | 0.67 [0.65, 0.70] / 2.71 [2.58, 2.91] | 0.62 [0.54, 0.66] | 0.70 [0.41, 1.07] / 0.70 [0.40, 1.09] | 0 | 0 |
| LibriSpeech test-other, ~90 s streams | 1.62 [1.56, 1.66] / 2.73 [2.62, 2.83] | 0.59 [0.57, 0.60] / 1.19 [1.16, 1.22] | 0.69 [0.64, 0.74] / 2.78 [2.62, 2.94] | 0.58 [0.54, 0.70] | 1.28 [1.00, 1.58] / 1.20 [0.89, 1.53] | 0 | 0 |

### 5.2 Streaming on an Apple M1

Mac mini (M1, 8-core GPU, 16 GB), MLX, fp16. FLEURS only: the LibriSpeech streaming runs were made on the 3090.
The two backends compute independently (2.33 s of M1 compute per FLEURS pl recording against 0.36 s on the 3090) and
still write the same streaming transcript on 757 of the 758 FLEURS pl recordings (the one difference is a comma for
a full stop), on all 647 FLEURS en recordings, and on 59 of the 60 FLEURS long streams (`runs/3090`, `runs/m1`). Offline they differ slightly more (832 against 829 word errors): forcing the finalised words as a prefix
keeps fp16 rounding from changing later steps.

| set | streams | WER offline | WER streaming | Δ WER, paired | end of speech to final, p50 / p95 s | erased / char | RTF |
|---|---|---|---|---|---|---|---|
| FLEURS pl | 758 | 5.78 [5.26, 6.33] | 6.19 [5.66, 6.75] | 0.41 [0.17, 0.66] | 0.95 [0.92, 0.97] / 2.02 [1.89, 2.30] | 0.29 | 0.183 |
| FLEURS en | 647 | 3.98 [3.53, 4.40] | 4.49 [4.01, 4.95] | 0.51 [0.32, 0.72] | 0.76 [0.74, 0.78] / 1.56 [1.48, 1.65] | 0.23 | 0.175 |
| FLEURS pl, ~90 s streams | 30 | 5.88 [4.91, 6.99] | 6.04 [5.17, 7.09] | 0.16 [-0.44, 0.80] | 1.22 [1.13, 1.33] / 2.47 [2.14, 2.70] | 0.21 | 0.394 |
| FLEURS en, ~90 s streams | 30 | 3.78 [3.26, 4.37] | 4.37 [3.67, 5.18] | 0.59 [0.21, 1.03] | 0.92 [0.88, 0.97] / 2.25 [1.87, 2.81] | 0.15 | 0.378 |

| set | final p50 / p95 s | stable p50 / p95 s | end of speech p50 / p95 s | first word p50 s | CER offline / streaming | trim fails | hard cuts |
|---|---|---|---|---|---|---|---|
| FLEURS pl | 1.82 [1.80, 1.83] / 2.87 [2.78, 2.97] | 0.70 [0.68, 0.70] / 1.87 [1.81, 1.95] | 0.95 [0.92, 0.97] / 2.02 [1.89, 2.30] | 0.16 [0.09, 0.17] | 2.13 [1.84, 2.43] / 2.34 [2.03, 2.67] | 0 | 0 |
| FLEURS en | 1.73 [1.72, 1.75] / 2.69 [2.61, 2.79] | 0.68 [0.67, 0.69] / 1.53 [1.45, 1.62] | 0.76 [0.74, 0.78] / 1.56 [1.48, 1.65] | 0.33 [0.33, 0.34] | 1.74 [1.51, 1.97] / 1.98 [1.74, 2.23] | 0 | 0 |
| FLEURS pl, ~90 s streams | 2.15 [2.12, 2.18] / 3.52 [3.35, 3.68] | 0.97 [0.94, 0.99] / 2.23 [2.07, 2.38] | 1.22 [1.13, 1.33] / 2.47 [2.14, 2.70] | 0.19 [0.09, 0.26] | 2.10 [1.62, 2.65] / 1.91 [1.51, 2.37] | 0 | 0 |
| FLEURS en, ~90 s streams | 2.01 [1.97, 2.04] / 3.32 [3.18, 3.56] | 0.94 [0.92, 0.97] / 2.19 [2.00, 2.46] | 0.92 [0.88, 0.97] / 2.25 [1.87, 2.81] | 0.46 [0.33, 0.57] | 1.54 [1.26, 1.86] / 1.83 [1.49, 2.20] | 0 | 0 |

### 5.3 Offline accuracy and speed

The same model on whole recordings, one recording at a time. RTX 3090: ctstream (`cuda`) against `transformers`
5.27 in fp16 on the same GPU. M1: ctstream (`mlx`) against mlx-audio 0.6.9, MLX's own port of the model, with its
documented defaults.

| set | runner | WER | RTFx (audio s / wall s) |
|---|---|---|---|
| FLEURS pl | cuda-transformers | 5.78 [5.26, 6.31] | 17.9 |
| FLEURS pl | cuda | 5.76 [5.24, 6.30] | 134.3 |
| FLEURS en | cuda-transformers | 3.99 [3.54, 4.41] | 27.0 |
| FLEURS en | cuda | 3.98 [3.53, 4.40] | 180.4 |
| LibriSpeech test-clean | cuda-transformers | 1.60 [1.46, 1.75] | 21.5 |
| LibriSpeech test-clean | cuda | 1.61 [1.47, 1.75] | 161.2 |
| LibriSpeech test-other | cuda-transformers | 3.26 [3.05, 3.46] | 22.9 |
| LibriSpeech test-other | cuda | 3.27 [3.06, 3.47] | 155.9 |

| set | runner | WER | RTFx (audio s / wall s) |
|---|---|---|---|
| FLEURS pl | mlx | 5.78 [5.26, 6.33] | 22.7 |
| FLEURS pl | mlxaudio | 5.72 [5.22, 6.24] | 18.6 |
| FLEURS en | mlx | 3.98 [3.53, 4.40] | 23.4 |
| FLEURS en | mlxaudio | 3.97 [3.52, 4.39] | 32.3 |
| LibriSpeech test-clean | mlx | 1.61 [1.47, 1.75] | 23.2 |
| LibriSpeech test-clean | mlxaudio | 1.60 [1.46, 1.75] | 27.0 |
| LibriSpeech test-other | mlx | 3.27 [3.06, 3.47] | 19.0 |
| LibriSpeech test-other | mlxaudio | 3.27 [3.06, 3.48] | 28.8 |

The paired WER differences between ctstream and each baseline (`scripts/score.py`) are within ±0.06 points. Every
interval includes zero except LibriSpeech test-other on the 3090, where `transformers` is 0.01 points better
[0.00, 0.02]: fp16 rounding tips a few close calls. The runtimes transcribe the same way and differ in speed.

One streaming step on the RTX 3090 (`scripts/bench_step.py`, median of repeated calls, window of 5 / 10 / 20 s):
encoder 0.006 / 0.007 / 0.008 s, decoder with the forced prefix 0.021 / 0.036 / 0.063 s, the whole step 0.028 /
0.043 / 0.072 s. From scratch (features, encoder, full decode) ctstream takes 0.040 / 0.070 / 0.126 s and `transformers`
0.28 / 0.55 / 1.03 s. On the M1 the whole
step takes 0.094 / 0.199 / 0.470 s in fp16, and 0.079 / 0.159 / 0.294 s with the 8-bit decoder.

### 5.4 What the numbers show

- **Streaming costs up to half a WER point.** The paired Δ WER is 0.16 (LibriSpeech test-clean) to 0.51 points
  (FLEURS en) on the test sets, the same on both devices. On the ~90 s streams the intervals are wide (30 streams
  each) and range from -0.24 to 0.59. The loss comes from words finalised before the end of the sentence: two
  agreeing hypotheses can both be wrong about a word that only the following words settle.
- **Most words wait for agreement, the last word waits for endpointing.** A word is final 1.5-2.2 s after it is
  spoken (median, *final*): it has to appear in two consecutive steps, one second apart. The last word of an
  utterance is final 0.6-0.8 s after the speaker stops on the 3090 and 0.8-1.2 s on the M1 (median), because
  endpointing does not wait for agreement.
- **Endpointing needs a pause.** In the LibriSpeech long streams consecutive utterances of a chapter often follow
  each other with no pause; there the end of an utterance waits for agreement, and its p95 rises to 2.7 s.
- **The display changes, the final text does not.** Partial text is revised at 0.13-0.29 characters per character
  of final text.
- **Long streams behave like short ones.** On ~90 s streams the window is trimmed many times; accuracy and latency
  stay in the range of single utterances, the trim never failed and the fallback hard cut never fired.
- **Compute is not the limit.** The 3090 spends 0.024-0.037 s of compute per second of audio, the M1 0.18-0.39 s;
  the M1's extra compute shows up as 0.1-0.5 s more latency. Most of the latency is set by the policy (hop,
  agreement, endpointing), not by the device.

### 5.5 Choosing the defaults

The defaults were chosen on the validation splits. The grid below varies the endpoint silence and the polling;
hop, window, keep and agreement were set by hand. On an Apple M3 Pro (MLX):

| set | poll s | endpoint silence s | Δ WER, paired | end of speech p50 / p95 s | erased / char |
|---|---|---|---|---|---|
| fleurs_en_dev | 0.1 | 0.4 | 0.63 [0.36, 0.92] | 0.46 [0.45, 0.48] / 1.28 [1.16, 1.41] | 0.22 |
| fleurs_en_dev | 0.1 | 0.6 | 0.27 [0.05, 0.47] | 0.64 [0.62, 0.65] / 1.40 [1.17, 1.57] | 0.24 |
| fleurs_en_dev | 0.1 | 0.8 | 0.24 [0.02, 0.46] | 0.85 [0.83, 0.86] / 1.48 [1.30, 1.57] | 0.24 |
| fleurs_en_dev | 1.0 | 0.4 | 0.22 [0.01, 0.42] | 0.94 [0.87, 0.99] / 1.50 [1.43, 1.57] | 0.23 |
| fleurs_pl_dev | 0.1 | 0.4 | 0.45 [0.07, 0.86] | 0.56 [0.55, 0.57] / 1.64 [1.48, 2.26] | 0.23 |
| fleurs_pl_dev | 0.1 | 0.6 | 0.35 [-0.02, 0.75] | 0.75 [0.74, 0.77] / 1.89 [1.59, 2.58] | 0.23 |
| fleurs_pl_dev | 0.1 | 0.8 | 0.24 [-0.21, 0.67] | 0.99 [0.96, 1.02] / 2.09 [1.80, 2.60] | 0.22 |
| fleurs_pl_dev | 1.0 | 0.4 | 0.17 [-0.27, 0.60] | 1.14 [1.07, 1.18] / 1.99 [1.82, 2.57] | 0.23 |

Shorter silence finalises the end of a sentence sooner but costs accuracy (0.4 s: +0.45 and +0.63 points); longer
silence or no polling recovers accuracy at more latency. 0.6 s keeps the median end-of-speech latency under a second
with less WER cost than 0.4 s (0.36 points less on en, 0.10 on pl). The same grid on the RTX 3090 agrees:

| set | poll s | endpoint silence s | Δ WER, paired | end of speech p50 / p95 s | erased / char |
|---|---|---|---|---|---|
| fleurs_en_dev | 0.1 | 0.4 | 0.63 [0.36, 0.92] | 0.42 [0.40, 0.44] / 1.23 [1.10, 1.37] | 0.22 |
| fleurs_en_dev | 0.1 | 0.6 | 0.25 [0.04, 0.45] | 0.60 [0.58, 0.61] / 1.33 [1.12, 1.54] | 0.24 |
| fleurs_en_dev | 0.1 | 0.8 | 0.23 [0.01, 0.45] | 0.80 [0.78, 0.82] / 1.42 [1.23, 1.54] | 0.24 |
| fleurs_en_dev | 1.0 | 0.4 | 0.21 [0.00, 0.41] | 0.90 [0.82, 0.94] / 1.46 [1.38, 1.54] | 0.23 |
| fleurs_pl_dev | 0.1 | 0.4 | 0.42 [0.03, 0.83] | 0.51 [0.51, 0.53] / 1.60 [1.42, 2.22] | 0.23 |
| fleurs_pl_dev | 0.1 | 0.6 | 0.35 [-0.02, 0.75] | 0.71 [0.70, 0.73] / 1.85 [1.54, 2.54] | 0.23 |
| fleurs_pl_dev | 0.1 | 0.8 | 0.25 [-0.20, 0.69] | 0.94 [0.92, 0.98] / 2.06 [1.75, 2.56] | 0.22 |
| fleurs_pl_dev | 1.0 | 0.4 | 0.19 [-0.27, 0.62] | 1.10 [1.03, 1.14] / 1.95 [1.78, 2.54] | 0.23 |
| ls_dev_other | 0.1 | 0.4 | 0.26 [0.10, 0.41] | 0.50 [0.49, 0.51] / 0.92 [0.90, 0.99] | 0.18 |

## 6. Reproducing

```bash
pip install -e ".[eval]"                       # add ",mlx" on Apple silicon
python scripts/prepare_data.py                 # all sets: FLEURS and LibriSpeech, validation and test
for s in fleurs_pl fleurs_en ls_clean ls_other; do python scripts/build_long.py $s; done
python scripts/eval_offline.py fleurs_pl       # ctstream offline
python scripts/eval_offline.py fleurs_pl --transformers       # the transformers baseline
python scripts/eval_stream.py fleurs_pl        # streaming, default StreamConfig
python scripts/eval_stream.py long_fleurs_pl
python scripts/bench_step.py --transformers    # one decoding step, ctstream vs transformers
python scripts/report_tables.py                # every table in this report, from runs/ and the folders in it
```

## References

Dominik Macháček, Raj Dabre, Ondřej Bojar. *Turning Whisper into Real-Time Transcription System.* IJCNLP-AACL 2023
System Demonstrations. https://aclanthology.org/2023.ijcnlp-demo.3/
