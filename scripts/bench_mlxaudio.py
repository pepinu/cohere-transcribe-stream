"""Offline baseline with mlx-audio's Cohere Transcribe 2 port (separate venv: mlx-audio pins its own deps).

python scripts/bench_mlxaudio.py <manifest> [--limit N] [--model CohereLabs/cohere-transcribe-2.0-nano]
Writes runs/offline_<manifest>_mlxaudio.jsonl (hyp, ref, timings); score it with `python scripts/score.py` from the
ctstream venv, which applies the same normaliser as every other number.
Runs mlx-audio's documented defaults except the language (given, as for our runs) and transcript_mode="verbatim"
(our prompt uses the verbatim tag).
"""
import argparse
import json
import os
import time

import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
rows = [json.loads(line) for line in open(os.path.join(ROOT, a.manifest + ".jsonl"))]
if a.limit:
    rows = rows[: a.limit]

import mlx.core as mx
from mlx_audio.stt import load

model = load(a.model)
out = os.path.join(os.path.dirname(ROOT), "runs", f"offline_{a.manifest}_mlxaudio.jsonl")
x0, _ = sf.read(os.path.join(ROOT, rows[0]["path"]), dtype="float32")
for _ in range(2):  # warm-up (kernel compilation), not timed
    model.generate(x0, language=rows[0]["lang"], transcript_mode="verbatim")
tot = 0.0
with open(out, "w") as f:
    for i, r in enumerate(rows):
        x, _ = sf.read(os.path.join(ROOT, r["path"]), dtype="float32")
        mx.synchronize()
        t0 = time.perf_counter()
        res = model.generate(x, language=r["lang"], transcript_mode="verbatim")
        mx.synchronize()
        dt = time.perf_counter() - t0
        tot += dt
        f.write(json.dumps(dict(id=r["id"], hyp=res.text.strip(), ref=r["ref"], lang=r["lang"], dur=r["dur"],
                                seconds=dt), ensure_ascii=False) + "\n")
        if i % 100 == 0:
            print(i, len(rows), flush=True)
dur = sum(r["dur"] for r in rows)
print(f"{a.manifest} mlx-audio n={len(rows)} {tot:.1f}s for {dur:.0f}s audio, RTFx {dur / tot:.1f}")
