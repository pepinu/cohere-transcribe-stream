"""The README's results tables, from runs/stream_summary.jsonl (scripts/eval_stream.py) and runs/offline_*.jsonl
(scripts/eval_offline.py, scripts/bench_mlxaudio.py). Only streaming runs with the default StreamConfig count; the
latest one per set and device wins.

python scripts/report_tables.py                      # every table, for runs/ and each machine's folder in it
python scripts/report_tables.py cuda                 # streaming accuracy and latency of the runs on one device
python scripts/report_tables.py --speed              # offline accuracy and speed of every runner found in runs/
python scripts/report_tables.py mlx --runs runs/m1   # results copied from another machine
python scripts/report_tables.py cuda --latency       # every latency and CER, for docs/REPORT.md
python scripts/report_tables.py mlx --grid           # every validation run: what the defaults were chosen on
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ctstream import StreamConfig  # noqa: E402
from ctstream.metrics import corpus_rate, counts  # noqa: E402

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
SETS = {"fleurs_pl": "FLEURS pl", "fleurs_en": "FLEURS en", "ls_clean": "LibriSpeech test-clean",
        "ls_other": "LibriSpeech test-other"}


def ci(v, d=2):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def latest_default_runs(summaries, device):
    """{manifest: summary} of the latest run with the default StreamConfig per manifest on device."""
    default = vars(StreamConfig())
    return {s["tag"].split("_h")[0]: s for s in summaries if s["device"] == device and s["config"] == default}


def streaming_table(runs):
    lines = ["| set | streams | WER offline | WER streaming | Δ WER, paired | end of speech to final, p50 / p95 s "
             "| erased / char | RTF |", "|---|---|---|---|---|---|---|---|"]
    for prefix, suffix in (("", ""), ("long_", ", ~90 s streams")):
        for key, label in SETS.items():
            s = runs.get(prefix + key)
            if s is not None:
                lines.append(f"| {label}{suffix} | {s['n']} | {ci(s['wer_offline'])} | {ci(s['wer_stream'])} "
                             f"| {ci(s['wer_delta'])} | {ci(s['endpoint_p50'])} / {ci(s['endpoint_p95'])} "
                             f"| {s['erased_per_char']:.2f} | {s['rtf']:.3f} |")
    return "\n".join(lines)


def latency_table(runs):
    lines = ["| set | final p50 / p95 s | stable p50 / p95 s | end of speech p50 / p95 s | first word p50 s "
             "| CER offline / streaming | trim fails | hard cuts |", "|---|---|---|---|---|---|---|---|"]
    for prefix, suffix in (("", ""), ("long_", ", ~90 s streams")):
        for key, label in SETS.items():
            s = runs.get(prefix + key)
            if s is not None:
                lines.append(f"| {label}{suffix} | {ci(s['final_p50'])} / {ci(s['final_p95'])} "
                             f"| {ci(s['stable_p50'])} / {ci(s['stable_p95'])} "
                             f"| {ci(s['endpoint_p50'])} / {ci(s['endpoint_p95'])} | {ci(s['first_p50'])} "
                             f"| {ci(s['cer_offline'])} / {ci(s['cer_stream'])} | {s['trim_fail']} | {s['hard_cut']} |")
    return "\n".join(lines)


def grid_table(summaries, device):
    """Every validation run on device, one row per manifest and StreamConfig: the runs the defaults were chosen on."""
    lines = ["| set | poll s | endpoint silence s | Δ WER, paired | end of speech p50 / p95 s | erased / char |",
             "|---|---|---|---|---|---|"]
    runs = {(s["tag"].split("_h")[0], s["config"]["poll"], s["config"]["endpoint_silence"]): s
            for s in summaries if s["device"] == device and "_dev" in s["tag"]}
    for (name, poll, silence), s in sorted(runs.items()):
        lines.append(f"| {name} | {poll} | {silence} | {ci(s['wer_delta'])} "
                     f"| {ci(s['endpoint_p50'])} / {ci(s['endpoint_p95'])} | {s['erased_per_char']:.2f} |")
    return "\n".join(lines)


def speed_table(runs_dir):
    lines = ["| set | runner | WER | RTFx (audio s / wall s) |", "|---|---|---|---|"]
    for key, label in SETS.items():
        for path in sorted(glob.glob(os.path.join(runs_dir, f"offline_{key}_*.jsonl"))):
            if f"offline_{key}_dev_" in path:
                continue  # validation splits: not in the speed table
            recs = [json.loads(line) for line in open(path)]
            err, n = zip(*(counts(r["ref"], r["hyp"], r["lang"]) for r in recs))
            runner = os.path.basename(path)[len(f"offline_{key}_"):-len(".jsonl")]
            rtfx = sum(r["dur"] for r in recs) / sum(r["seconds"] for r in recs)
            lines.append(f"| {label} | {runner} | {ci(corpus_rate(err, n))} | {rtfx:.1f} |")
    return "\n".join(lines)


def everything(runs_dir):
    """Every table for runs_dir and each folder in it that holds results (runs/3090, runs/m1 ...)."""
    out = []
    for d in [runs_dir] + sorted(glob.glob(os.path.join(runs_dir, "*", ""))):
        path = os.path.join(d, "stream_summary.jsonl")
        summaries = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
        for device in sorted({s["device"] for s in summaries}):
            runs = latest_default_runs(summaries, device)
            out.append(f"## {os.path.basename(os.path.normpath(d))}: {device}")
            out += [t for t in (streaming_table(runs), latency_table(runs), grid_table(summaries, device))
                    if t.count("\n") > 1]
        speed = speed_table(d)
        if speed.count("\n") > 1:
            out += [f"## {os.path.basename(os.path.normpath(d))}: offline", speed]
    return "\n\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("device", nargs="?", help="the device tag of the streaming runs: cuda, mlx, cpu")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--latency", action="store_true", help="with a device: every latency and CER, for docs/REPORT.md")
    ap.add_argument("--grid", action="store_true", help="with a device: every validation run, for docs/REPORT.md")
    ap.add_argument("--runs", default=RUNS, help="the directory with the run outputs (default: runs/)")
    a = ap.parse_args()
    if not (a.device or a.speed):
        print(everything(a.runs))
    if a.speed:
        print(speed_table(a.runs))
    if a.device:
        summaries = [json.loads(line) for line in open(os.path.join(a.runs, "stream_summary.jsonl"))]
        runs = latest_default_runs(summaries, a.device)
        if a.grid:
            print(grid_table(summaries, a.device))
        else:
            print(latency_table(runs) if a.latency else streaming_table(runs))
