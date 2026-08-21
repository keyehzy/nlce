"""The results store: naming, lookup, and the two reach figures."""

import os
from fractions import Fraction as F

from nlce import results


def _fake(observable="gap", kind="bond", size=8, v=F(1, 20)):
    return {"observable": observable, "kind": kind, "lattice": "triangular",
            "size": size, "order": size, "v": v, "reliable_order": size,
            "exact_order": 4, "EN": [F(0), F(-1)], "Hp": {}, "Hh": {}}


def test_save_and_load_roundtrip(isolated):
    path = results.save(_fake())
    assert os.path.basename(path) == "gap_bond_triangular_o8_v1over20.pkl"
    got = results.load("gap", "bond", 8)
    assert len(got) == 1 and got[0]["v"] == F(1, 20)


def test_load_sorts_by_v(isolated):
    for v in (F(1, 4), F(0), F(1, 10)):
        results.save(_fake(v=v))
    assert [r["v"] for r in results.load("gap", "bond", 8)] == [
        F(0), F(1, 10), F(1, 4)]


def test_load_does_not_cross_kinds_or_sizes(isolated):
    results.save(_fake(kind="bond", size=8))
    results.save(_fake(kind="site", size=8))
    results.save(_fake(kind="bond", size=9))
    assert len(results.load("gap", "bond", 8)) == 1
    assert len(results.load("gap", "site", 8)) == 1
    assert len(results.load("gap", "bond", 9)) == 1


def test_reliable_and_exact_differ_for_bond_runs(isolated):
    r = _fake()
    assert results.reliable(r) == 9
    assert results.exact(r) == 5
    assert results.reliable(r, "EN") == [F(0), F(-1)]


def test_exact_falls_back_when_absent():
    r = _fake()
    del r["exact_order"]
    assert results.exact(r) == r["reliable_order"] + 1
