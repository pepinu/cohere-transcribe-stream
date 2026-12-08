"""Time one streaming decoding step on this machine: features, encoder over the window, decoder (committed words
forced as the prefix, then greedy), and optionally transformers doing the same work (processor + generate).

python scripts/bench_step.py [--device auto|cuda|mlx|cpu] [--quantize 8] [--windows 5 10 20] [--reps 20]
       [--transformers] [--out runs/bench_<device>.json]

Audio: the bundled test clip looped to the window length. The forced prefix is the first half of the window's words,
as in a stream that has committed half of its window.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ctstream  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--device", default="auto")
ap.add_argument("--quantize", type=int, default=None)
ap.add_argument("--windows", type=float, nargs="+", default=[5, 10, 20])
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--transformers", action="store_true", help="also time the transformers reference")
ap.add_argument("--out", default=None)
a = ap.parse_args()
model = ctstream.load(a.device, quantize=a.quantize)
core, features, tok = model._core, model._features, model._processor.tokenizer
sync = torch.cuda.synchronize if model.device == "cuda" else (lambda: None)
clip, _ = sf.read(os.path.join(os.path.dirname(__file__), "..", "tests", "data", "fleurs_pl_dev_1525_0.flac"),
                  dtype="float32")


def timeit(fn, reps):
    """Median and 90th percentile wall time of fn, after 3 warm-up calls."""
    for _ in range(3):
        fn()
    times = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), float(np.percentile(times, 90))


hw = torch.cuda.get_device_name(0) if model.device == "cuda" else platform.processor() or platform.machine()
res = dict(device=model.device, quantize=a.quantize, hardware=hw, version=ctstream.__version__, rows=[])


def bench_window(w, reference):
    x = np.tile(clip, int(np.ceil(w * 16000 / len(clip))))[: int(w * 16000)]
    xt = torch.from_numpy(x)
    feats = features(xt)
    enc = core.encode(feats)
    prompt = core.prompt_ids(tok, "pl")
    words = core.decode(enc, prompt)
    prefix = prompt + words[: len(words) // 2]
    row = dict(window_s=w, tokens=len(words), features=timeit(lambda: features(xt), a.reps),
               encoder=timeit(lambda: core.encode(feats), a.reps),
               decoder=timeit(lambda: core.decode(enc, prefix), a.reps),
               decoder_from_scratch=timeit(lambda: core.decode(enc, prompt), a.reps))
    row["step"] = row["features"][0] + row["encoder"][0] + row["decoder"][0]
    if reference is not None:
        row["transformers_from_scratch"] = timeit(lambda: reference.generate(x, "pl"), max(5, a.reps // 4))
    return row


reference = None
if a.transformers and model.device != "mlx":
    from reference import Reference
    reference = Reference(model)
for w in a.windows:
    res["rows"].append(bench_window(w, reference))
    print(json.dumps(res["rows"][-1]))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
