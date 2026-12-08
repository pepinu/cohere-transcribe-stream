"""Offline baseline: every utterance transcribed in one pass with full context (Model.transcribe).

python scripts/eval_offline.py <manifest> [--device auto|cuda|mlx|cpu] [--quantize 8] [--limit N] [--transformers]

Writes runs/offline_<manifest>_<device>.jsonl (the baseline scripts/eval_stream.py compares against) and prints
corpus WER and CER with 95 % bootstrap confidence intervals, and the speed as RTFx (seconds of audio per second).
--transformers runs the transformers implementation instead (scripts/reference.py): the baseline for both.
"""
import argparse
import json
import os
import sys
import time

import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ctstream  # noqa: E402
from ctstream.metrics import corpus_rate, counts, fmt  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("manifest")
ap.add_argument("--device", default="auto")
ap.add_argument("--quantize", type=int, default=None)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--transformers", action="store_true", help="run the transformers baseline instead of ctstream")
a = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = [json.loads(line) for line in open(os.path.join(ROOT, "data", a.manifest + ".jsonl"))]
rows = rows[: a.limit] if a.limit else rows
model = ctstream.load(a.device, quantize=a.quantize)
device = model.device + (f"-q{a.quantize}" if a.quantize else "")
transcribe = model.transcribe
if a.transformers:
    from reference import Reference
    reference = Reference(model)
    transcribe, device = reference.transcribe, f"{reference.device}-transformers"
sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
out = os.path.join(ROOT, "runs", f"offline_{a.manifest}_{device}.jsonl")
os.makedirs(os.path.dirname(out), exist_ok=True)

for r in rows[:3]:  # warm-up (CUDA Graph capture, MLX compilation)
    transcribe(sf.read(os.path.join(ROOT, "data", r["path"]), dtype="float32")[0], r["lang"])
recs = []
with open(out, "w") as f:
    for r in rows:
        x, _ = sf.read(os.path.join(ROOT, "data", r["path"]), dtype="float32")
        sync(); t0 = time.perf_counter()
        hyp = transcribe(x, r["lang"])
        sync(); dt = time.perf_counter() - t0
        e, n = counts(r["ref"], hyp, r["lang"])
        ce, cn = counts(r["ref"], hyp, r["lang"], "char")
        recs.append(dict(id=r["id"], hyp=hyp, ref=r["ref"], lang=r["lang"], dur=r["dur"], err=e, n=n, cerr=ce, cn=cn,
                         seconds=dt))
        f.write(json.dumps(recs[-1], ensure_ascii=False) + "\n")
col = lambda k: [r[k] for r in recs]  # noqa: E731
audio, wall = sum(col("dur")), sum(col("seconds"))
print(f"{a.manifest} n={len(recs)} WER {fmt(corpus_rate(col('err'), col('n')))} "
      f"CER {fmt(corpus_rate(col('cerr'), col('cn')))} | {audio:.0f} s audio in {wall:.1f} s, RTFx {audio / wall:.1f} "
      f"({device}, ctstream {ctstream.__version__})")
