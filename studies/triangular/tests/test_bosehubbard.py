"""The Bose-Hubbard series against an independent rational recursion.

`nlce_triangular.pt` expresses the model as data for `nlce.core.kernel` -- a
state space, diagonal channels, hopping terms -- and the engine returns the
series.  What this file checks is that the translation is faithful, against
`reference_pt`, which computes the ground-state series with sparse dictionaries
of Fractions and shares no code with either the engine or the term encoding.

The effective Hamiltonian and the multi-parameter series are checked against
the Python routines they replaced, which are preserved here rather than in the
library for exactly this purpose.
"""

from fractions import Fraction as F

import pytest
import reference_pt

from nlce.core import kernel
from nlce_triangular.pt import (
    Cluster, series_inverse, series_mul)


def chain(nbonds):
    return nbonds + 1, [(i, i + 1) for i in range(nbonds)]


def ring(n):
    return n, [(i, (i + 1) % n) for i in range(n)]


CASES = [chain(3), chain(4), chain(6), ring(4), ring(5), ring(6)]
COUPLINGS = [F(0), F(1, 4), F(-1, 4), F(3, 20)]


@pytest.mark.parametrize("L,bonds", CASES)
@pytest.mark.parametrize("v", COUPLINGS)
def test_ground_state_matches_the_rational_reference(L, bonds, v):
    order = 8
    assert (Cluster(L, bonds, v=v).gs_series(order)
            == reference_pt.gs_series(L, bonds, order, v))


@pytest.mark.parametrize("order", [12, 14])
def test_high_orders(order):
    """The orders an order-14 run needs, where the coefficients are widest."""
    L, bonds = chain(4)
    v = F(1, 4)
    assert (Cluster(L, bonds, v=v).gs_series(order)
            == reference_pt.gs_series(L, bonds, order, v))


@pytest.mark.parametrize("v", COUPLINGS)
@pytest.mark.parametrize("sector", [+1, -1])
def test_effective_hamiltonian_matches_python(v, sector):
    """The Bloch block series, against the recursion the engine replaced."""
    L, bonds = ring(5)
    cl = Cluster(L, bonds, v=v)
    got = cl.heff_series(4, sector)
    want = _python_heff(cl, 4, sector)
    assert got == want


@pytest.mark.parametrize("v", [F(0), F(1, 4)])
def test_multi_parameter_matches_python(v):
    """K = 2, with the antisymmetric weights the chiral channel uses."""
    L, bonds = ring(5)
    cl = Cluster(L, bonds, v=v)
    w = [(1, -1)] * len(bonds)
    got = cl.gs_series_multi(4, [w], maxdeg=2)
    want = _python_multi(cl, 4, [w], 2)
    assert got == want


def test_hellmann_feynman_identity():
    """<T> from the g^1 coefficient equals the one from the contraction.

    Two routes to dE/dg that share no code in the engine -- the multi-parameter
    recursion, and the left/right contraction -- so agreeing is a check on both
    that goes through no reference implementation at all.
    """
    L, bonds = ring(4)
    cl = Cluster(L, bonds, v=F(1, 4))
    w = [(1, 1)] * len(bonds)
    from_series = cl.gs_series_multi(5, [w], maxdeg=1)[(1,)]
    from_contraction = cl.expect_series(5, cl.hop_op())
    assert from_series == from_contraction


@pytest.mark.parametrize("v", [F(0), F(1, 4), F(-1, 4)])
def test_correlations_match_python(v):
    """Every site pair, against the sparse-dictionary contraction."""
    L, bonds = ring(5)
    cl = Cluster(L, bonds, v=v)
    got = cl.corr_series(4)
    want = _python_corr(cl, 4)
    assert set(got) == set(want)
    for pair in want:
        assert got[pair] == want[pair], pair


def test_expectation_of_a_product_matches_python():
    """A chained observable: the chiral moment is two weighted hops."""
    L, bonds = ring(5)
    cl = Cluster(L, bonds, v=F(1, 4))
    w = [(1, -1)] * len(bonds)
    K = cl.hop_op(weights=w)
    got = cl.expect_series(4, [kernel.scale(K, -1), K])

    def applyA(vec):
        out = cl.apply_hop(cl.apply_hop(vec, weights=w), weights=w)
        return {st: -a for st, a in out.items() if a}

    assert got == _python_expect(cl, 4, applyA)


def test_correlations_are_symmetric_in_the_pair():
    cl = Cluster(*ring(4), v=F(1, 4))
    got = cl.corr_series(4)
    for u in range(4):
        for w in range(4):
            if u != w:
                assert got[(u, w)] == got[(w, u)]


def test_truncated_nmax_is_refused():
    """The kernel carries the full occupation basis and has no nmax."""
    with pytest.raises(ValueError):
        Cluster(3, [(0, 1), (1, 2)], nmax=2).gs_series(4)


def test_degeneracy_raises():
    """v = 1 makes |2,0> degenerate with the Mott state on a single bond."""
    with pytest.raises(ZeroDivisionError):
        Cluster(2, [(0, 1)], v=F(1)).gs_series(4)


# --------------------------------------------------------------------------
# the Python recursions the engine replaced, kept as references
# --------------------------------------------------------------------------

def _python_heff(cl, order, sector):
    L = cl.L
    if sector == +1:
        def ref_state(j):
            s = [1] * L
            s[j] = 2
            return tuple(s)
        ED = F(1)
    else:
        def ref_state(j):
            s = [1] * L
            s[j] = 0
            return tuple(s)
        ED = F(0)

    P = {ref_state(j): j for j in range(L)}
    Pset = set(P)
    psi = [[{ref_state(j): F(1)}] for j in range(L)]
    h = [[[F(0)] * (order + 1) for _ in range(L)] for _ in range(L)]
    for j in range(L):
        h[j][j][0] = ED

    for k in range(1, order + 1):
        newpsi = []
        for j in range(L):
            acc = cl.apply_hop(psi[j][k - 1])
            for st, amp in acc.items():
                if st in Pset:
                    h[P[st]][j][k] = amp
            for m in range(1, k):
                for i in range(L):
                    c = h[i][j][m]
                    if c:
                        _vadd(acc, psi[i][k - m], -c)
            newpsi.append(cl.resolvent(acc, ED, Pset))
        for j in range(L):
            psi[j].append(newpsi[j])

    emott = cl.gs_series(order)
    for j in range(L):
        for k in range(order + 1):
            h[j][j][k] -= emott[k]
    return h


def _python_multi(cl, order, extras, maxdeg):
    K = len(extras)
    ref = tuple([1] * cl.L)
    P = {ref}
    psi = {(0, (0,) * K): {ref: F(1)}}
    E = {(0, (0,) * K): F(0)}

    allkeys = []
    for n in range(order + 1):
        for m in _multi(K, maxdeg):
            allkeys.append((n, m))
    allkeys.sort(key=lambda km: (km[0] + sum(km[1]), km[0]))

    for (n, m) in allkeys:
        if (n, m) == (0, (0,) * K):
            continue
        acc = {}
        if n >= 1 and (n - 1, m) in psi:
            _vadd(acc, cl.apply_hop(psi[(n - 1, m)]))
        for k in range(K):
            if m[k] >= 1:
                mm = list(m)
                mm[k] -= 1
                mm = tuple(mm)
                if (n, mm) in psi:
                    _vadd(acc, cl.apply_hop(psi[(n, mm)], weights=extras[k]))
        E[(n, m)] = acc.get(ref, F(0))
        for (n2, m2), e2 in list(E.items()):
            if not e2 or (n2, m2) == (0, (0,) * K):
                continue
            n3 = n - n2
            m3 = tuple(m[k] - m2[k] for k in range(K))
            if n3 < 0 or any(z < 0 for z in m3) or (n3, m3) == (n, m):
                continue
            if (n3, m3) in psi:
                _vadd(acc, psi[(n3, m3)], -e2)
        psi[(n, m)] = cl.resolvent(acc, F(0), P)

    return {m: [E.get((n, m), F(0)) for n in range(order + 1)]
            for m in _multi(K, maxdeg)}


def _vadd(a, b, c=1):
    for st, amp in b.items():
        if amp:
            new = a.get(st, F(0)) + c * amp
            if new:
                a[st] = new
            elif st in a:
                del a[st]
    return a


def _multi(K, maxdeg):
    if K == 0:
        yield ()
        return
    for first in range(maxdeg + 1):
        for rest in _multi(K - 1, maxdeg - first):
            yield (first,) + rest


def _contract(order, left, right):
    out = [F(0)] * (order + 1)
    for i in range(order + 1):
        for j in range(order + 1 - i):
            x, y = left[i], right[j]
            if len(x) > len(y):
                x, y = y, x
            acc = F(0)
            for st, c in x.items():
                d = y.get(st)
                if d:
                    acc += c * d
            if acc:
                out[i + j] += acc
    return out


def _python_expect(cl, order, applyA):
    rpsi, Er = cl.gs_series_psi(order)
    lpsi, El = cl.gs_left_series(order)
    assert Er[:order + 1] == El[:order + 1]
    norm = _contract(order, lpsi, rpsi)
    num = _contract(order, lpsi, [applyA(rpsi[b]) for b in range(order + 1)])
    return series_mul(num, series_inverse(norm, order), order)


def _python_corr(cl, order):
    out = {}
    for u in range(cl.L):
        for w in range(cl.L):
            if u == w:
                continue
            out[(u, w)] = _python_expect(
                cl, order,
                lambda vec, u=u, w=w: cl.apply_hop(vec, weights=[(1, 1)],
                                                   bonds=[(u, w)]))
    return out
