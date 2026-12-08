# Attribution

**Unofficial project.** Not affiliated with, endorsed by or supported by Cohere or Cohere Labs. "Cohere" and
"Cohere Transcribe" are used only to say which model this runtime runs.

This repository contains **code only** (Apache License 2.0, see `LICENSE` and `NOTICE`). It downloads and runs the
model weights of **Cohere Transcribe 2.0 Nano** (`CohereLabs/cohere-transcribe-2.0-nano`) by Cohere Labs, which are distributed under
the **Apache License 2.0**. No weights are redistributed here. Use of the weights is governed by their license:
https://www.apache.org/licenses/LICENSE-2.0 and the model card at
https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano. The full Apache License 2.0 text, verbatim, is in
`LICENSE`.

The reference implementation we match numerically is `transformers` (`models/cohere_asr_v2`, Apache-2.0,
Hugging Face). Evaluation data: FLEURS (CC BY 4.0, Google) and LibriSpeech (CC BY 4.0, OpenSLR), downloaded by
`scripts/prepare_data.py` from the Hugging Face Hub, not redistributed. The one exception is a single FLEURS clip used
by the tests, `tests/data/fleurs_pl_dev_1525_0.flac`; see `tests/data/ATTRIBUTION.md`.

## Streaming policy

The LocalAgreement-n commit rule over a re-processed sliding audio buffer, with the confirmed text fed back as the
decoder prefix, follows **whisper_streaming** by Dominik Macháček, Raj Dabre and Ondřej Bojar, *Turning Whisper into
Real-Time Transcription System* (IJCNLP-AACL 2023 System Demonstrations, https://aclanthology.org/2023.ijcnlp-demo.3/),
code at https://github.com/ufal/whisper_streaming (MIT).
No code was copied; the implementation here (`ctstream/stream.py`) is written for this model: the window is cut at
word ends given by the model's own alignment head, and trailing silence finalises pending words (endpointing).
