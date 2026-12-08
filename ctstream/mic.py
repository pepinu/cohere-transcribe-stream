"""Live microphone captions: ctstream-mic --language pl [--device auto|cuda|mlx|cpu] [--input NAME]

Final text is printed normally, the still-changing partial in grey. Ctrl+C ends the stream and prints the final text.
Needs the `mic` extra: pip install "ctstream[mic]" (PortAudio).
"""
from __future__ import annotations

import argparse
import queue
import shutil
import sys

import numpy as np

from . import SAMPLE_RATE, StreamConfig, load

GREY, RESET, ERASE_TO_END = "\033[90m", "\033[0m", "\033[K"


def show(final: str, partial: str, shown_final: int) -> int:
    """Print newly finalised text once, over the old partial; redraw the partial after it without moving the cursor."""
    new = final[shown_final:]
    if new:
        sys.stdout.write(ERASE_TO_END + new)
        shown_final = len(final)
    width = shutil.get_terminal_size().columns
    tail = partial
    col = len(final) - (final.rfind("\n") + 1)
    tail = tail[: max(0, width - (col % width) - 1)]
    sys.stdout.write("\0337" + GREY + tail + RESET + ERASE_TO_END + "\0338")  # save cursor, draw partial, restore
    sys.stdout.flush()
    return shown_final


def drain(q: queue.Queue) -> np.ndarray:
    """Wait for the next packet, then take every packet already waiting: a slow step catches up in one go."""
    packets = [q.get()]
    while not q.empty():
        packets.append(q.get_nowait())
    return np.concatenate(packets)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", default="en", help="ISO 639-1 code, one of ctstream.LANGUAGES")
    ap.add_argument("--device", default="auto", help="auto | cuda | mlx | cpu")
    ap.add_argument("--hop", type=float, default=StreamConfig.hop, help="seconds of audio per decoding step")
    ap.add_argument("--input", default=None, help="sound input device (name or index); default: system default")
    a = ap.parse_args()
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        sys.exit(f"ctstream-mic needs the mic extra: pip install \"ctstream[mic]\" (on Linux also libportaudio2): {e}")

    print("loading model ...", file=sys.stderr)
    model = load(a.device)
    stream = model.stream(a.language, config=StreamConfig(hop=a.hop))
    print(f"{model.device}: speak (Ctrl+C to stop)", file=sys.stderr)
    q: queue.Queue = queue.Queue()

    def on_audio(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    shown = 0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=SAMPLE_RATE // 10,
                        device=a.input, callback=on_audio):
        try:
            while True:
                update = stream.feed(drain(q))
                shown = show(update.final, update.partial, shown)
        except KeyboardInterrupt:
            pass
    show(stream.close().final, "", shown)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
