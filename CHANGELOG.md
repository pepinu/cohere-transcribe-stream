# Changelog

## 0.1.0 (2026-12-08)

First release.

- Streaming API: `ctstream.load()`, `Model.stream()`, `Stream.feed()` / `close()`, `Update`; `ctstream.transcribe()`.
- Backends: CUDA (fp16, CUDA Graphs), MLX on Apple silicon (fp16, optional 8/4-bit decoder), CPU.
- `ctstream-mic`: live captions from the microphone.
- Evaluation scripts with confidence intervals; results in the README and `docs/REPORT.md`.
