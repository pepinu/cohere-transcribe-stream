"""Score transcripts written by any runner (one JSON object per line with hyp, ref, lang), with the same normaliser and
confidence intervals as the evaluation scripts. Two files on the same utterances also give the paired difference.

python scripts/score.py runs/offline_fleurs_pl_dev_mlx.jsonl [runs/offline_fleurs_pl_dev_mlxaudio.jsonl]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ctstream.metrics import corpus_rate, counts, fmt, paired_diff


def score(path):
    recs = {r["id"]: r for r in map(json.loads, open(path))}
    words = {i: counts(r["ref"], r["hyp"], r["lang"]) for i, r in recs.items()}
    chars = {i: counts(r["ref"], r["hyp"], r["lang"], "char") for i, r in recs.items()}
    print(f"{os.path.basename(path)}: n={len(recs)} WER {fmt(corpus_rate(*zip(*words.values())))} "
          f"CER {fmt(corpus_rate(*zip(*chars.values())))}")
    return words


if __name__ == "__main__":
    scored = [score(p) for p in sys.argv[1:]]
    if len(scored) == 2:
        a, b = scored
        ids = sorted(a.keys() & b.keys())
        delta = paired_diff([a[i][0] for i in ids], [b[i][0] for i in ids], [a[i][1] for i in ids])
        print(f"WER second - first, paired over {len(ids)} utterances: {fmt(delta)} points")
