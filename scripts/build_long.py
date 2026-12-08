"""Long streams for streaming tests: concatenate consecutive utterances (same LibriSpeech chapter; FLEURS in file
order) to ~target seconds. python scripts/build_long.py <manifest> [target_s=90] [max_streams=30]"""
import json
import os
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
SR = 16000


def group_streams(rows, target, same_group=True):
    """Consecutive rows in runs of about target seconds: a run closes once it reaches target, or (same_group) when
    the next row is from another group. Runs shorter than target / 2 are dropped."""
    streams, cur = [], []

    def close():
        if cur and sum(r["dur"] for r in cur) >= target * 0.5:
            streams.append(list(cur))
        cur.clear()

    for r in rows:
        if cur and same_group and r["group"] != cur[-1]["group"]:
            close()
        cur.append(r)
        if sum(x["dur"] for x in cur) >= target:
            close()
    close()
    return streams


def spread(streams, k):
    """At most k streams, evenly spaced over the set (many speakers), deterministic."""
    if len(streams) <= k:
        return streams
    return [streams[i] for i in np.linspace(0, len(streams) - 1, k).round().astype(int)]


def write_stream(rows, name, out_dir):
    """Concatenate the rows' audio into out_dir/<name>.wav; return its manifest record."""
    parts, chunks, off = [], [], 0.0
    for r in rows:
        a, _ = sf.read(os.path.join(ROOT, r["path"]), dtype="float32")
        chunks.append(a)
        parts.append(dict(id=r["id"], offset=round(off, 4), dur=len(a) / SR))
        off += len(a) / SR
    a = np.concatenate(chunks)
    path = os.path.join(out_dir, name + ".wav")
    sf.write(path, a, SR, subtype="FLOAT")
    return dict(id=name, path=os.path.relpath(path, ROOT), lang=rows[0]["lang"], ref=" ".join(r["ref"] for r in rows),
                dur=round(len(a) / SR, 3), parts=parts)


def main(man, target=90.0, max_streams=30):
    rows = [json.loads(line) for line in open(os.path.join(ROOT, man + ".jsonl"))]
    streams = spread(group_streams(rows, target, same_group=not man.startswith("fleurs")), max_streams)
    out_dir = os.path.join(ROOT, "long_" + man)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(ROOT, f"long_{man}.jsonl"), "w") as f:
        for k, st in enumerate(streams):
            f.write(json.dumps(write_stream(st, f"s{k:03d}", out_dir), ensure_ascii=False) + "\n")
    print(man, len(streams), "streams", round(sum(sum(r["dur"] for r in s) for s in streams) / 60, 1), "min")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not 1 <= len(args) <= 3:
        raise SystemExit(__doc__)
    main(args[0], *(float(args[1]),)[: len(args) > 1], *(int(args[2]),)[: len(args) > 2])
