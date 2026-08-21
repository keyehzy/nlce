"""The PT engine against the explicit results in Elstner & Monien's appendix.

Elstner's table uses x_E = t/U with H_hop = -t sum(...); our convention is
H_hop = +x sum(...), so ours equals theirs with x_E -> -x on the odd orders.
The even-order energies below are therefore convention-independent, and the
H_eff tables are quoted in our (+t) convention.
"""

from fractions import Fraction as F

import pytest

from nlce_triangular.pt import Cluster


def chain(nbonds, v=0):
    """Open Bose-Hubbard chain of `nbonds` bonds at unit filling."""
    return Cluster(nbonds + 1, [(i, i + 1) for i in range(nbonds)], v=v)


@pytest.mark.parametrize("nbonds,want", [
    (1, [F(0), F(0), F(-4), F(0), F(16), F(0), F(-128)]),
    (2, [F(0), F(0), F(-8), F(0), F(20), F(0), F(40, 3)]),
    (3, [F(0), F(0), F(-12), F(0), F(24), F(0), F(392, 9)]),
])
def test_chain_ground_state_energy(nbonds, want):
    assert chain(nbonds).gs_series(6) == want


@pytest.mark.parametrize("nbonds,want", [
    (1, {(0, 0): [F(1), F(0), F(5, 2)],
         (0, 1): [F(0), F(2), F(0), F(-3, 2)],
         (1, 0): [F(0), F(2), F(0), F(-3, 2)]}),
    (2, {(0, 0): [F(1), F(0), F(5, 2), F(0)],
         (0, 1): [F(0), F(2), F(0), F(-21, 2)],
         (0, 2): [F(0), F(0), F(-2), F(0)],
         (1, 0): [F(0), F(2), F(0), F(0)],
         (1, 1): [F(1), F(0), F(5), F(0)],
         (1, 2): [F(0), F(2), F(0), F(0)],
         (2, 0): [F(0), F(0), F(-2), F(0)],
         (2, 1): [F(0), F(2), F(0), F(-21, 2)],
         (2, 2): [F(1), F(0), F(5, 2), F(0)]}),
    (3, {(0, 3): [F(0), F(0), F(0), F(6)],
         (1, 2): [F(0), F(2), F(0), F(-9)],
         (1, 1): [F(1), F(0), F(5), F(0)]}),
])
def test_chain_particle_heff(nbonds, want):
    h = chain(nbonds).heff_series(3, +1)
    for (u, w), want_s in want.items():
        assert h[u][w][:len(want_s)] == want_s, "H(%d,%d)" % (u, w)


def test_chain_hole_heff_one_bond():
    """The holon hop amplitude is n_0 * x = x in the transformed basis."""
    hh = chain(1).heff_series(3, -1)
    assert hh[0][0][:4] == [F(0), F(0), F(4), F(0)]
    assert hh[0][1][:4] == [F(0), F(1), F(0), F(0)]


def test_hopping_sign_convention():
    """Odd orders flip sign with x, even orders do not."""
    plus = chain(2).gs_series(4)
    assert plus[1] == 0 and plus[3] == 0        # no odd terms at half filling
    assert plus[2] < 0                          # second order lowers E


def test_interaction_enters_only_the_denominator():
    """V shifts the intermediate state, not the matrix element.

    Hopping on a 1-bond chain reaches (2,0), whose energy is 1 - v: the doublon
    costs U, and the (n_i-1)(n_j-1) term returns -v.  Second order is therefore
    -4/(1-v), i.e. a repulsive V makes it *more* negative by shrinking the
    excitation energy -- not less, which is the easy sign error here.
    """
    assert chain(1, v=0).gs_series(2)[2] == F(-4)
    assert chain(1, v=F(1, 4)).gs_series(2)[2] == F(-4) / (1 - F(1, 4))
    assert chain(1, v=F(-1, 4)).gs_series(2)[2] == F(-4) / (1 + F(1, 4))


def test_series_helpers_are_inverse():
    from nlce_triangular.pt import series_inverse, series_mul
    a = [F(1), F(2), F(-3), F(5)]
    prod = series_mul(a, series_inverse(a, 3), 3)
    assert prod == [F(1), F(0), F(0), F(0)]


# --------------------------------------------------------------- caching ----

def test_gs_series_cache_extends_to_a_longer_order():
    """The memo must not hand back a short series when more was asked for."""
    from nlce_triangular.pt import Cluster
    cl = chain(2)
    cl.gs_series(2)
    assert cl.gs_series(6) == Cluster(3, [(0, 1), (1, 2)]).gs_series(6)


def test_gs_series_cache_is_per_cluster():
    """Two clusters must not share a ground-state series."""
    assert chain(1).gs_series(4) != chain(2).gs_series(4)


def test_e0_memo_agrees_with_a_fresh_computation():
    from nlce_triangular.pt import Cluster
    cl = Cluster(3, [(0, 1), (1, 2)], v=F(1, 5))
    for st in ((1, 1, 1), (2, 0, 1), (0, 3, 0), (2, 1, 0)):
        want = cl._e0(st)
        assert cl.e0(st) == want            # first call fills the memo
        assert cl.e0(st) == want            # second reads it
