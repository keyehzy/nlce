"""The C++ multimodular kernel against the Python recursion it replaces.

Every case here is checked coefficient by coefficient against
`Cluster.gs_series` running in Python, because the failure mode that matters is
not a crash: a modular solve that loses a prime, or a reconstruction accepted
before it has converged, returns a plausible-looking series that is simply
wrong.  So the comparisons run past the orders the benchmark covered (12 and
14), on both signs of v, and with the reconstruction deliberately starved.
"""

from fractions import Fraction as F

import pytest

from nlce.core import ptfast
from nlce.core.pt import Cluster

pytestmark = pytest.mark.skipif(not ptfast.available(),
                                reason="PT kernel not built (nlce build-kernel)")


@pytest.fixture
def python_backend(monkeypatch):
    """Force the reference side onto the Python recursion."""
    monkeypatch.setenv("NLCE_PT_BACKEND", "python")


def chain(nbonds, v=0):
    return Cluster(nbonds + 1, [(i, i + 1) for i in range(nbonds)], v=v)


def ring(n, v=0):
    return Cluster(n, [(i, (i + 1) % n) for i in range(n)], v=v)


CASES = [
    (chain, 3, 8), (chain, 4, 10), (chain, 6, 8),
    (ring, 4, 10), (ring, 5, 8), (ring, 6, 6),
]
COUPLINGS = [F(0), F(1, 4), F(-1, 4), F(3, 20)]


@pytest.mark.parametrize("build,n,order", CASES)
@pytest.mark.parametrize("v", COUPLINGS)
def test_matches_python(build, n, order, v, python_backend):
    cl = build(n, v=v)
    assert ptfast.gs_series(cl.L, cl.bonds, order, v) == cl.gs_series(order)


@pytest.mark.parametrize("order", [12, 14])
def test_high_orders(order, python_backend):
    """The orders an order-14 run needs, which the benchmark never validated."""
    cl = chain(4, v=F(1, 4))
    assert ptfast.gs_series(cl.L, cl.bonds, order, cl.v) == cl.gs_series(order)


def test_matrix_free_agrees_with_csr():
    cl = ring(6, v=F(1, 4))
    csr = ptfast.gs_series(cl.L, cl.bonds, 8, cl.v, mode="csr")
    free = ptfast.gs_series(cl.L, cl.bonds, 8, cl.v, mode="matrix-free")
    assert csr == free


def test_auto_mode_regenerates_hops_under_a_tight_budget():
    cl = ring(6, v=F(1, 4))
    stats = {}
    ptfast.gs_series(cl.L, cl.bonds, 8, cl.v, csr_budget_gb=0.0, stats=stats)
    assert stats["hops"] == "matrix-free"


def test_bad_primes_are_rejected_not_reported(python_backend):
    """Small primes make the rejection path fire, which 61-bit primes never do.

    A prime dividing the denominator of v, or one where a resolvent denominator
    happens to vanish, must be discarded and replaced -- never mistaken for a
    degeneracy and never allowed into the CRT.
    """
    cl = ring(5, v=F(1, 7))
    stats = {}
    got = ptfast.gs_series(cl.L, cl.bonds, 6, cl.v, prime_bits=5,
                           max_primes=4000, stats=stats)
    assert stats["bad_primes"] > 0
    assert got == cl.gs_series(6)


def test_degeneracy_raises_like_python():
    """v = 1 makes |2,0> degenerate with the Mott state on a single bond."""
    cl = chain(1, v=F(1))
    with pytest.raises(ZeroDivisionError):
        ptfast.gs_series(cl.L, cl.bonds, 4, cl.v)


def test_unconverged_reconstruction_is_an_error_not_a_guess():
    """Running out of primes must fail; the unconfirmed value is not an answer."""
    cl = ring(6, v=F(1, 4))
    with pytest.raises(ptfast.KernelError):
        ptfast.gs_series(cl.L, cl.bonds, 10, cl.v, max_primes=2)


def test_too_many_sites_is_refused():
    with pytest.raises(ptfast.KernelError):
        ptfast.gs_series(16, [(i, i + 1) for i in range(15)], 4, 0)


# --------------------------------------------------------------------------
# the Cluster.gs_series fast path
# --------------------------------------------------------------------------

def test_cluster_uses_the_kernel_when_available(monkeypatch):
    monkeypatch.setenv("NLCE_PT_BACKEND", "auto")
    cl = ring(5, v=F(1, 4))
    calls = []
    real = ptfast.gs_series
    monkeypatch.setattr(ptfast, "gs_series",
                        lambda *a, **k: calls.append(a) or real(*a, **k))
    assert cl.gs_series(6) == ring(5, v=F(1, 4)).gs_series_multi(6, [])[()]
    assert calls


def test_python_backend_bypasses_the_kernel(monkeypatch):
    monkeypatch.setenv("NLCE_PT_BACKEND", "python")
    monkeypatch.setattr(ptfast, "gs_series",
                        lambda *a, **k: pytest.fail("kernel was called"))
    assert chain(2).gs_series(4) == [F(0), F(0), F(-8), F(0), F(20)]


def test_oversized_cluster_falls_back_to_python(monkeypatch):
    """16 sites is past the 4-bit packing; auto must answer, not fail."""
    monkeypatch.setenv("NLCE_PT_BACKEND", "auto")
    assert chain(16).gs_series(2) == [F(0), F(0), F(-64)]


def test_required_backend_refuses_to_fall_back_silently(monkeypatch):
    monkeypatch.setenv("NLCE_PT_BACKEND", "cpp")
    with pytest.raises(ptfast.KernelError):
        chain(16).gs_series(2)


def test_truncated_nmax_stays_in_python(monkeypatch):
    """The kernel has no nmax; a cluster that truncates must not use it."""
    monkeypatch.setenv("NLCE_PT_BACKEND", "auto")
    monkeypatch.setattr(ptfast, "gs_series",
                        lambda *a, **k: pytest.fail("kernel was called"))
    cl = Cluster(3, [(0, 1), (1, 2)], nmax=2)
    cl.gs_series(4)
