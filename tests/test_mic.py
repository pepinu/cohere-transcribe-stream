"""The terminal side of ctstream-mic. No model weights or sound card needed."""
import queue
import re

import numpy as np

from ctstream.mic import drain, show


def test_drain_takes_everything_waiting_in_order():
    q = queue.Queue()
    for k in range(3):
        q.put(np.full(2, k, np.float32))
    assert drain(q).tolist() == [0, 0, 1, 1, 2, 2]
    assert q.empty()


def render(out: str) -> str:
    """What a one-line terminal shows after `out`: handles \\r, erase line/to end, save/restore cursor, colours."""
    line, col, saved = [], 0, 0
    for tok in re.findall(r"\033\[[0-9;]*[A-Za-z]|\0337|\0338|.", out, re.S):
        if tok == "\r":
            col = 0
        elif tok == "\0337":
            saved = col
        elif tok == "\0338":
            col = saved
        elif tok == "\033[2K":
            line = []
        elif tok == "\033[K":
            del line[col:]
        elif tok.startswith("\033["):
            continue                                   # colour
        else:
            line[col:col + 1] = [tok]
            col += 1
    return "".join(line)


def test_the_screen_keeps_final_text_and_shows_the_latest_partial(capsys):
    shown = show("Hello", " wor", 0)
    out = capsys.readouterr().out
    assert render(out) == "Hello wor"
    for final, partial in [("Hello", " world"), ("Hello world.", ""), ("Hello world.", " How"),
                           ("Hello world. How are", " you")]:
        shown = show(final, partial, shown)
        out += capsys.readouterr().out
        assert render(out) == final + partial
    assert shown == len("Hello world. How are")


def test_final_text_is_written_once(capsys):
    shown = show("Hello", " wor", 0)
    show("Hello", " world", shown)
    out = capsys.readouterr().out
    assert out.count("Hello") == 1
