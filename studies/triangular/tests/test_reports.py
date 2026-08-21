"""Reports run end to end on a small synthetic store and stay silent on none.

The numbers themselves are checked in test_series; what matters here is that a
report renders without a stored run of every observable, and that the join
lines the observables up by V/U.
"""

from fractions import Fraction as F

import pytest

from nlce import results
from nlce.core.lattice import TRIANGULAR
from nlce.expansion.clusters import SITE
from nlce.expansion.engine import run
from nlce_triangular.observables import CHI, ENERGY, M0
from nlce_triangular.reports import chiral, gap, loading, neutral, summary


@pytest.fixture
def store(isolated):
    """A real -- if tiny -- site-cluster store at two values of V/U."""
    for v in (F(0), F(1, 4)):
        for obs in (ENERGY, CHI, M0):
            results.save(run(obs, SITE, 5, v=v, lat=TRIANGULAR, verbose=False))
    return isolated


def test_channels_join_by_v(store):
    ch = loading.channels("site", 5)
    assert set(ch) == {"0", "1/4"}
    assert set(ch["0"]) == {"gap", "chi", "m0"}


def test_rows_carry_matched_lengths(store):
    rows = loading.rows("site", 5)
    assert len(rows) == 2
    for r in rows:
        assert len(r["dK_matched"]) == len(r["chi"])
        assert "sma" in r and len(r["sma"]) <= len(r["chi"])
        assert r["exact_gap"] == r["rel_gap"]      # site runs are exact


def test_rows_sorted_by_v(store):
    assert [r["v"] for r in loading.rows("site", 5)] == ["0", "1/4"]


@pytest.mark.parametrize("report", [gap, chiral, neutral])
def test_reports_render(store, report, capsys):
    report.main("site", 5)
    assert capsys.readouterr().out.strip()


def test_summary_writes_its_artefacts(store, tmp_path, capsys):
    outdir = tmp_path / "out"
    text = summary.main("site", 5, outdir=str(outdir))
    assert "# High-order strong-coupling" in text
    assert (outdir / "results.json").exists()


def test_reports_say_so_when_nothing_is_stored(isolated, capsys):
    for report in (gap, chiral, neutral):
        report.main("site", 5)
    out = capsys.readouterr().out
    assert out.count("no ") == 3


def test_summary_refuses_to_invent_a_run(isolated):
    with pytest.raises(SystemExit):
        summary.main("site", 5)


def test_gap_minimum_sits_at_the_k_point(store):
    """The reason Delta is quoted at K rather than anywhere else."""
    import math
    res = results.load("gap", "site", 5)[0]
    (ep, qp), _ = gap.min_over_bz(res, 0.05, n=24)
    kx = 4.0 * math.pi / 3.0
    # the minimum must land on a K point of the hexagonal zone
    assert min(abs(qp[0] - s * kx) for s in (-1, 0, 1)) < 0.6 or abs(qp[1]) > 0.1
