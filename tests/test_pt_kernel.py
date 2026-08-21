"""The compiled kernel against an independent rational reference.

Every case is checked coefficient by coefficient against `reference_pt`, which
runs the recursion in exact rational arithmetic without sharing any code with
the kernel.  That is the whole safety net now that there is no Python fallback
in the library, and the failure mode it guards is not a crash: a modular solve
that loses a prime, or a reconstruction accepted before it converged, returns a
plausible-looking series that is simply wrong.
"""

from fractions import Fraction as F

import pytest
import reference_pt

from nlce.core import ptkernel
from nlce.core.pt import Cluster


def chain(nbonds):
    return nbonds + 1, [(i, i + 1) for i in range(nbonds)]


def ring(n):
    return n, [(i, (i + 1) % n) for i in range(n)]


CASES = [chain(3), chain(4), chain(6), ring(4), ring(5), ring(6)]
COUPLINGS = [F(0), F(1, 4), F(-1, 4), F(3, 20)]


@pytest.mark.parametrize("L,bonds", CASES)
@pytest.mark.parametrize("v", COUPLINGS)
def test_matches_the_rational_reference(L, bonds, v):
    order = 8
    assert (ptkernel.gs_series(L, bonds, order, v)
            == reference_pt.gs_series(L, bonds, order, v))


@pytest.mark.parametrize("order", [12, 14])
def test_high_orders(order):
    """The orders an order-14 run needs, where the coefficients are widest."""
    L, bonds = chain(4)
    v = F(1, 4)
    assert (ptkernel.gs_series(L, bonds, order, v)
            == reference_pt.gs_series(L, bonds, order, v))


def test_cluster_gs_series_is_the_kernel():
    L, bonds = ring(5)
    cl = Cluster(L, bonds, v=F(1, 4))
    assert cl.gs_series(8) == reference_pt.gs_series(L, bonds, 8, F(1, 4))


def test_matrix_free_agrees_with_csr():
    L, bonds = ring(6)
    csr = ptkernel.gs_series(L, bonds, 8, F(1, 4), mode="csr")
    free = ptkernel.gs_series(L, bonds, 8, F(1, 4), mode="matrix-free")
    assert csr == free


def test_auto_mode_regenerates_hops_under_a_tight_budget():
    L, bonds = ring(6)
    rep = {}
    ptkernel.gs_series(L, bonds, 8, F(1, 4), csr_budget_gb=0.0, report=rep)
    assert rep["hops"] == "matrix-free"


def test_bad_primes_are_rejected_not_reported():
    """Small primes make the rejection path fire, which 61-bit primes never do.

    A prime dividing the denominator of v, or one where a resolvent denominator
    happens to vanish, must be discarded and replaced -- never mistaken for a
    degeneracy and never allowed into the CRT.
    """
    L, bonds = ring(5)
    v = F(1, 7)
    rep = {}
    got = ptkernel.gs_series(L, bonds, 6, v, prime_bits=5, max_primes=4000,
                             report=rep)
    assert rep["bad_primes"] > 0
    assert got == reference_pt.gs_series(L, bonds, 6, v)


def test_degeneracy_raises_like_the_reference():
    """v = 1 makes |2,0> degenerate with the Mott state on a single bond."""
    L, bonds = chain(1)
    with pytest.raises(ZeroDivisionError):
        ptkernel.gs_series(L, bonds, 4, F(1))
    with pytest.raises(ZeroDivisionError):
        reference_pt.gs_series(L, bonds, 4, F(1))


def test_unconverged_reconstruction_is_an_error_not_a_guess():
    """Running out of primes must fail; the unconfirmed value is not an answer."""
    L, bonds = ring(6)
    with pytest.raises(RuntimeError):
        ptkernel.gs_series(L, bonds, 10, F(1, 4), max_primes=2)


def test_too_many_sites_is_refused():
    """Past the 4-bit packing the kernel must refuse rather than truncate."""
    L, bonds = chain(16)
    with pytest.raises(ValueError):
        ptkernel.gs_series(L, bonds, 4, 0)
    with pytest.raises(ValueError):
        Cluster(L, bonds).gs_series(4)


def test_truncated_nmax_is_refused():
    """The kernel has no nmax; a cluster that truncates must not reach it."""
    with pytest.raises(ValueError):
        Cluster(3, [(0, 1), (1, 2)], nmax=2).gs_series(4)


def test_bad_bonds_are_rejected():
    with pytest.raises(ValueError):
        ptkernel.gs_series(3, [(0, 3)], 2, 0)
    with pytest.raises(ValueError):
        ptkernel.gs_series(3, [(1, 1)], 2, 0)
