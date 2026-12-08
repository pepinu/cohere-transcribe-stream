"""Stream a recording through ctstream as if it were live, printing words as they become final.

python examples/stream_file.py talk.wav --language en [--realtime]
"""
import argparse
import time

import soundfile as sf

import ctstream

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--language", default="en")
ap.add_argument("--realtime", action="store_true", help="pace the audio at real-time speed")
args = ap.parse_args()

audio, sample_rate = sf.read(args.path, dtype="float32", always_2d=True)
if sample_rate != ctstream.SAMPLE_RATE:
    raise SystemExit(f"{args.path} is {sample_rate} Hz; this example expects {ctstream.SAMPLE_RATE} Hz mono")

model = ctstream.load()
packet = ctstream.SAMPLE_RATE // 10  # 100 ms, like a sound card callback
with model.stream(language=args.language) as stream:
    for start in range(0, len(audio), packet):
        update = stream.feed(audio[start:start + packet, 0])
        if update.new:
            print(update.new, end="", flush=True)
        if args.realtime:
            time.sleep(packet / ctstream.SAMPLE_RATE)
    update = stream.close()
print(update.new)
