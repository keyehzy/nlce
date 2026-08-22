"""End-to-end validation of the assembled series.

The two strongest checks available without an independent code are here:

  * a Hellmann-Feynman identity that the g^2 (susceptibility) machinery must
    satisfy exactly, which exercises multi-parameter RS perturbation theory,
    the subtraction and the embedding sums together;
  * agreement between the bond and site expansions wherever both are exact --
    two genuinely different cluster decompositions of the same lattice sum.
"""

from fractions import Fraction as F

import pytest

from nlce.core.graphs import edges_from_cert
from nlce.core.lattice import TRIANGULAR
from nlce_triangular.pt import Cluster
from nlce.expansion import geometry
from nlce.expansion.classify import PLAIN
from nlce.expansion.clusters import BOND, SITE
from nlce.expansion.cumulant import SeriesShape, cumulants
from nlce.expansion.engine import run
from nlce_triangular.observables import CHI, ENERGY, M0, SQ
from nlce_triangular.observables.chiral import sma_series
from nlce_triangular.observables.energy import GAMMA, KPT, gap_series

ZERO = F(0)
NB = 5


def test_g2_machinery_matches_the_energy_series(isolated):
    """If the perturbation is T itself then E(x, g) = E(x + g), exactly.

    So the coefficient of g^2 x^m in the per-site energy must be
    C(m+2,2) e_{m+2}, with e_n the ground-state energy coefficients.  This runs
    the same code path as chi_c -- multi-parameter RS, subcluster subtraction,
    embedding sums -- against an answer known in closed form.
    """
    geo = geometry.geometry(BOND, NB, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    keys, mult = geo["keys"], geo["mult"]

    raw = {}
    for cert in keys:
        nv, edges = edges_from_cert(cert)
        cl = Cluster(nv, edges, v=ZERO)
        raw[cert] = cl.gs_series_multi(NB, [[(1, 1)] * len(edges)],
                                       maxdeg=2)[(2,)]
    weights = cumulants(BOND, keys, raw, NB, SeriesShape(), PLAIN)

    c2 = [ZERO] * (NB + 1)
    for cert, m in mult.items():
        for k in range(NB + 1):
            if weights[cert][k]:
                c2[k] += m * weights[cert][k]

    e = run(ENERGY, BOND, NB, v=0, lat=TRIANGULAR, verbose=False)["EN"]
    # an n-bond cluster reaches the g^2 part already at x^(n-2), so the
    # identity holds up to x^(NB-2)
    for m in range(NB - 1):
        assert c2[m] == F((m + 2) * (m + 1), 2) * e[m + 2], "x^%d" % m


@pytest.mark.parametrize("v", [F(0), F(1, 4)])
def test_bond_and_site_expansions_agree(isolated, v):
    """Two different cluster decompositions must give the same lattice sum.

    Compared only over the range where both are exact: the site run's whole
    length, which at V/U != 0 is longer than the bond run's.
    """
    bond = run(ENERGY, BOND, 5, v=v, lat=TRIANGULAR, verbose=False)
    site = run(ENERGY, SITE, 5, v=v, lat=TRIANGULAR, verbose=False)
    n = min(bond["exact_order"], site["exact_order"]) + 1
    assert n >= 3
    assert bond["EN"][:n] == site["EN"][:n]
    assert (gap_series(TRIANGULAR, bond, KPT)[:n]
            == gap_series(TRIANGULAR, site, KPT)[:n])


@pytest.mark.parametrize("obs,key", [(CHI, "chi"), (M0, "m0")])
def test_chiral_bond_and_site_expansions_agree(isolated, obs, key):
    bond = run(obs, BOND, 5, v=0, lat=TRIANGULAR, verbose=False)
    site = run(obs, SITE, 5, v=0, lat=TRIANGULAR, verbose=False)
    n = min(bond["exact_order"], site["exact_order"]) + 1
    assert n >= 3
    assert bond[key][:n] == site[key][:n]


def test_known_energy_and_gap_series(isolated):
    """Locked-in values: any change to these is a change in the physics."""
    res = run(ENERGY, BOND, 5, v=0, lat=TRIANGULAR, verbose=False)
    assert res["EN"] == [F(0), F(0), F(-12), F(72), F(-660), F(7808)]
    assert gap_series(TRIANGULAR, res, KPT) == [
        F(1), F(-9), F(27), F(-288), F(13113, 4), F(-5517211, 100)]
    assert gap_series(TRIANGULAR, res, GAMMA) == [
        F(1), F(18), F(-81), F(819), F(-54891, 4), F(11459377, 50)]


def test_known_chiral_series(isolated):
    assert run(CHI, BOND, 5, v=0, lat=TRIANGULAR, verbose=False)["chi"][:4] == [
        F(24), F(432), F(2640), F(31232)]
    assert run(M0, BOND, 5, v=0, lat=TRIANGULAR, verbose=False)["m0"][:4] == [
        F(12), F(144), F(180), F(6912)]


def test_gap_is_positive_and_closes_with_x(isolated):
    """Physical sanity: a Mott gap of 1 at x=0, decreasing as x grows."""
    res = run(ENERGY, SITE, 5, v=0, lat=TRIANGULAR, verbose=False)
    d = gap_series(TRIANGULAR, res, KPT)
    assert d[0] == 1                      # the Mott gap is U at zero hopping
    assert d[1] < 0                       # and closes at first order


def test_structure_factor_has_no_onsite_term(isolated):
    """S(r) is a correlator: the r = 0 entry is not part of it."""
    res = run(SQ, SITE, 4, v=0, lat=TRIANGULAR, verbose=False)
    assert (0, 0) not in res["S"]
    assert res["S"], "expected some non-zero displacements"


def test_sma_series_is_the_moment_ratio():
    """E_SMA = 2 m_0 / (chi_c/N), as a power series."""
    m0 = [F(1), F(2), F(3)]
    chi = [F(2), F(0), F(0)]
    assert sma_series(m0, chi, 2) == [F(1), F(2), F(3)]


def test_dispersion_rejects_irrational_points(isolated):
    """The exact transform must refuse a q where the phases are not rational."""
    res = run(ENERGY, SITE, 3, v=0, lat=TRIANGULAR, verbose=False)
    with pytest.raises(ValueError, match="half-integral"):
        gap_series(TRIANGULAR, res, (0.37, 0.11))
