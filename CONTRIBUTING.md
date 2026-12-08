# Contributing

Issues and pull requests are welcome.

## Setup

```bash
git clone https://github.com/pepinu/cohere-transcribe-stream
cd cohere-transcribe-stream
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",mlx" on Apple silicon
```

## Tests

```bash
pytest -m "not model"   # fast unit tests, no weights needed (what CI runs)
pytest                  # everything, including end-to-end tests that download the model (0.9 GB) on first use
```

The end-to-end tests check what the README claims: the live API produces exactly the text of the evaluated policy,
packet size does not change the result, the core matches the `transformers` reference, and the MLX port matches the
core.

## Changing the streaming policy

The accuracy and latency tables in the README come from `scripts/eval_stream.py` on the test splits, run once per
release. Tuning uses the validation splits (`*_dev` sets) only: a change to `ctstream/stream.py` or to the
`StreamConfig` defaults needs validation numbers in the pull request, before and after, on the same device, with the
paired WER difference and its confidence interval. Keeping the test splits out of tuning is what makes the README
numbers an honest estimate.

## Style

`ruff check .` must pass. Keep functions small and names plain; comments say why, not what.

## Releasing

Bump `version` in `pyproject.toml` and add a `CHANGELOG.md` entry, then push a tag `vX.Y.Z`. The `release`
workflow checks that the tag matches the version, builds the sdist and wheel, and publishes them to PyPI through
Trusted Publishing (no token in the repository).
