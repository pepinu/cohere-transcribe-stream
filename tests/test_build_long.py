"""How long evaluation streams are cut from a set (scripts/build_long.py). No audio needed."""
from scripts.build_long import group_streams, spread


def rows(*spec):
    """rows(("a", 40), ("a", 40), ("b", 30)) -> manifest rows with a group and a duration."""
    return [dict(id=f"u{i}", group=g, dur=d) for i, (g, d) in enumerate(spec)]


def ids(streams):
    return [[r["id"] for r in s] for s in streams]


def test_a_stream_closes_once_it_reaches_the_target():
    assert ids(group_streams(rows(("a", 40), ("a", 40), ("a", 20), ("a", 50), ("a", 50)), 90)) == \
        [["u0", "u1", "u2"], ["u3", "u4"]]


def test_a_stream_never_crosses_groups_when_asked():
    r = rows(("a", 60), ("b", 60), ("b", 60))
    assert ids(group_streams(r, 90, same_group=True)) == [["u0"], ["u1", "u2"]]
    assert ids(group_streams(r, 90, same_group=False)) == [["u0", "u1"], ["u2"]]   # FLEURS: file order only


def test_streams_shorter_than_half_the_target_are_dropped():
    assert ids(group_streams(rows(("a", 40), ("b", 50), ("c", 30)), 90)) == [["u1"]]


def test_spread_keeps_at_most_k_evenly_spaced():
    assert spread(list(range(10)), 4) == [0, 3, 6, 9]
    assert spread(list(range(3)), 4) == [0, 1, 2]
