"""Evaluate streaming in simulated real time: accuracy against the references and the offline transcript, and latency
with the device's measured compute (a step's output is available only after it has been computed).

python scripts/eval_stream.py <manifest> [--device auto|cuda|mlx|cpu] [--quantize 8] [--hop 1.0] [--poll 0.1]
       [--window 20] [--keep 6] [--agreement 2] [--endpoint-silence 0.6] [--limit N]

Needs data/<manifest>.jsonl (scripts/prepare_data.py, scripts/build_long.py) and runs/offline_<set>_<device>.jsonl
(scripts/eval_offline.py): the offline transcript is the accuracy baseline, and its word end times (from the model's
alignment head) are the reference times for latency. Each stream gets --tail s of low noise appended, so that the end
of the file does not hide end-of-speech latency.

Writes one record per stream to runs/stream_<tag>.jsonl, appends a summary to runs/stream_summary.jsonl, and prints
corpus metrics with 95 % bootstrap confidence intervals (streams are the resampling unit).
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ctstream  # noqa: E402
from ctstream.api import make_policy  # noqa: E402
from ctstream.metrics import fmt, score_stream, summarize  # noqa: E402
from ctstream.stream import simulate  # noqa: E402

SR = ctstream.SAMPLE_RATE
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("manifest")
ap.add_argument("--device", default="auto")
ap.add_argument("--quantize", type=int, default=None)
ap.add_argument("--hop", type=float, default=ctstream.StreamConfig.hop)
ap.add_argument("--poll", type=float, default=ctstream.StreamConfig.poll)
ap.add_argument("--window", type=float, default=ctstream.StreamConfig.window)
ap.add_argument("--keep", type=float, default=ctstream.StreamConfig.keep)
ap.add_argument("--agreement", type=int, default=ctstream.StreamConfig.agreement)
ap.add_argument("--endpoint-silence", type=float, default=ctstream.StreamConfig.endpoint_silence)
ap.add_argument("--tail", type=float, default=3.0, help="seconds of low noise appended to every stream")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
config = ctstream.StreamConfig(hop=a.hop, poll=a.poll, window=a.window, keep=a.keep, agreement=a.agreement,
                               endpoint_silence=a.endpoint_silence)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA, RUNS = os.path.join(ROOT, "data"), os.path.join(ROOT, "runs")
rows = [json.loads(line) for line in open(os.path.join(DATA, a.manifest + ".jsonl"))]
rows = rows[: a.limit] if a.limit else rows
base = a.manifest.removeprefix("long_")
model = ctstream.load(a.device, quantize=a.quantize)
device = model.device + (f"-q{a.quantize}" if a.quantize else "")
offline = {r["id"]: r for r in map(json.loads, open(os.path.join(RUNS, f"offline_{base}_{device}.jsonl")))}
sync = torch.cuda.synchronize if model.device == "cuda" else (lambda: None)
tag = (f"{a.manifest}_h{a.hop}_p{a.poll}_w{a.window}_k{a.keep}_a{a.agreement}_e{a.endpoint_silence}_{device}")


# ---------------------------------------------------------------- reference word times: offline transcript, aligned
align_path = os.path.join(RUNS, f"align_{base}.json")
align = json.load(open(align_path)) if os.path.exists(align_path) else {}


def offline_words(uid, lang):
    """[(word, start, end)] of the offline transcript of utterance uid."""
    if uid not in align:
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits
        x, _ = sf.read(os.path.join(DATA, base, uid + ".wav"), dtype="float32")
        feats = model._features(torch.from_numpy(x))
        _, ctc = model._core.encode(feats, want_ctc=True)
        try:
            res = model._processor.align_word_timestamps(
                offline[uid]["hyp"], CohereAsrV2AlignmentLogits(word_timestamp_logits=ctc[None].float().cpu()),
                attention_mask=torch.ones(1, feats.shape[0], dtype=torch.long), language=lang)
            align[uid] = [(c["text"], *c["timestamp"]) for c in res["chunks"]]
        except (ValueError, RuntimeError) as ex:  # an utterance the aligner cannot place adds no latency samples
            print("alignment failed", uid, ex)
            align[uid] = []
    return align[uid]


def reference_words(r):
    """[(word, start, end, ends_utterance)] in stream time, and the offline transcript, for stream r."""
    ref_words, offline_text = [], []
    for p in r.get("parts") or [dict(id=r["id"], offset=0.0)]:
        ws = offline_words(p["id"], r["lang"])
        ref_words += [(w, s + p["offset"], e + p["offset"], j == len(ws) - 1) for j, (w, s, e) in enumerate(ws)]
        offline_text.append(offline[p["id"]]["hyp"])
    return ref_words, " ".join(offline_text)


def evaluate(r, rng):
    x, _ = sf.read(os.path.join(DATA, r["path"]), dtype="float32")
    x = np.concatenate([x, (1e-4 * rng.standard_normal(int(a.tail * SR))).astype(np.float32)])
    ref_words, off = reference_words(r)
    ticks_policy = make_policy(model, r["lang"], config)
    ticks = simulate(ticks_policy.step, x, config.poll, sync)
    return dict(id=r["id"], dur=len(x) / SR, **score_stream(ticks, r["ref"], off, ref_words, r["lang"]),
                trim_fail=ticks_policy.policy.n_trim_fail, hard_cut=ticks_policy.policy.n_hard_cut)


rng = np.random.default_rng(0)
recs = []
with open(os.path.join(RUNS, f"stream_{tag}.jsonl"), "w") as f:
    for r in rows:
        recs.append(evaluate(r, rng))
        f.write(json.dumps(recs[-1], ensure_ascii=False) + "\n")
        f.flush()
json.dump(align, open(align_path, "w"), ensure_ascii=False)

s = dict(tag=tag, version=ctstream.__version__, config=vars(config), **summarize(recs),
         trim_fail=sum(r["trim_fail"] for r in recs), hard_cut=sum(r["hard_cut"] for r in recs), device=device)
with open(os.path.join(RUNS, "stream_summary.jsonl"), "a") as f:
    f.write(json.dumps(s) + "\n")
print(f"{tag}: n={s['n']} WER stream {fmt(s['wer_stream'])} offline {fmt(s['wer_offline'])} "
      f"delta {fmt(s['wer_delta'])} | vs offline {fmt(s['wer_vs_offline'])} | CER {fmt(s['cer_stream'])} "
      f"vs {fmt(s['cer_offline'])}")
print(f"  final p50 {fmt(s['final_p50'])} p95 {fmt(s['final_p95'])} | stable p50 {fmt(s['stable_p50'])} "
      f"p95 {fmt(s['stable_p95'])} | endpoint p50 {fmt(s['endpoint_p50'])} p95 {fmt(s['endpoint_p95'])} "
      f"| first p50 {fmt(s['first_p50'])}")
print(f"  erased/char {s['erased_per_char']:.3f} | RTF {s['rtf']:.3f} | step p95 max {s['step_p95_max']:.3f} s"
      f" | trim fails {s['trim_fail']} hard cuts {s['hard_cut']}")
