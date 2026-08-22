"""The chiral (bond-current) channel: susceptibility chi_c and moment m_0.

Order parameter.  j is the point-group-odd, T-odd chiral current built from the
K-point pattern (see `nlce_triangular.current`):

    j = sum_{<pq>} S(p->q) * i ( b^dag_p b_q - b^dag_q b_p ) .

j is odd under the 60 degree rotation and under inversion, and odd under time
reversal.  Under the mirror about the a1 axis the pattern is invariant; under
C6 it changes sign.  Since both observables are quadratic in j, every
point-group image of a cluster carries the same weight.

chi_c.  With H = H0 + x T + g K  (K = -i j, real and antisymmetric), E(x, g) is
real-analytic and the coefficient c2 of g^2 gives  chi_c / N = 2 c2.

m_0.  The first spectral moment <j^2>/N of the same channel, from which the
single-mode-approximation energy  E_SMA = 2 m_0 / (chi_c/N)  follows.

Both share the decorated geometry and the decorated subtraction; they differ
only in the per-cluster kernel and in a factor of 2.  The sign rule itself
lives in `nlce_triangular.current`.
"""

from fractions import Fraction as F

from nlce.core import kernel
from nlce.core.graphs import edges_from_cert
from nlce_triangular.pt import Cluster, series_inverse, series_mul
from nlce.expansion.cumulant import SeriesShape
from nlce.expansion.engine import Observable
from nlce_triangular.current import CHIRAL

ZERO = F(0)


def _cluster_and_weights(key, v):
    """The finite cluster of a decorated class, and its signed bond weights."""
    cert, pat = key
    nv, edges = edges_from_cert(cert)
    cl = Cluster(nv, edges, v=v)
    return cl, [(pat[i], -pat[i]) for i in range(len(edges))]


def chi_kernel(key, order, v):
    """g^2 coefficient series of the cluster ground-state energy."""
    cl, w = _cluster_and_weights(key, v)
    return cl.gs_series_multi(order, [w], maxdeg=2)[(2,)]


def m0_kernel(key, order, v):
    """<j^2> series of one decorated cluster class.

    K = -i j is the signed hopping, so j^2 = -K^2 and the observable is the
    product of two weighted hoppings with a minus sign, handed to the engine as
    a chain rather than composed into one operator: composing them would need a
    four-site table, which at soft-core filling is large.
    """
    cl, w = _cluster_and_weights(key, v)
    K = cl.hop_op(weights=w)
    return cl.expect_series(order, [kernel.scale(K, -1), K])


class _Chiral(Observable):
    """Shared plumbing of the two chiral-channel observables."""

    shape = SeriesShape()
    #: classes must keep the current pattern, not just the graph
    classifier = CHIRAL
    #: chi_c and m_0 sum over whole clusters, so the pair table is not built
    needs_pairs = False
    #: decorated classes are numerous and individually cheap
    chunksize = 4
    report_every = 200
    scale = 1

    def reliable_order(self, kind, size):
        """Where an s-cluster first contributes, minus one.

        Two of the hops are supplied by the source insertions themselves rather
        than by the expansion, so a cluster starts contributing earlier here
        than it does for the energy.  For bond clusters that is two orders
        earlier, x^(nb-2).  For site clusters the two insertions supply only one
        *distinct* link -- the g^2 term must still close back to the reference
        state -- so an s-site cluster starts at x^(s-2) rather than x^(s-1).
        Measured at v = 0 and 1/4: the first non-zero weight sits at exactly
        that power for every size, with no v-dependence.

        The bond expansion's x^(nb-2) has the same shape but counts bonds, and
        holds only at V/U = 0.
        """
        return size - 2

    def exact_order(self, kind, size, v):
        if kind.name == "site" or F(v) == 0:
            return size - 2
        # measured: only ceil(nb/2) coefficients survive at V != 0
        return -(-size // 2) - 1

    def assemble(self, kind, lat, geo, weights, order):
        out = [ZERO] * (order + 1)
        for key, m in geo["mult"].items():
            w = weights[key]
            for k in range(order + 1):
                if w[k]:
                    out[k] += self.scale * m * w[k]
        return {self.name: out}


class ChiralSusceptibility(_Chiral):
    name = "chi"
    kernel = "nlce_triangular.observables.chiral:chi_kernel"
    scale = 2                      # chi_c/N = 2 * (g^2 coefficient)


class ChiralMoment(_Chiral):
    name = "m0"
    kernel = "nlce_triangular.observables.chiral:m0_kernel"
    scale = 1                      # m_0 = <j^2>/N carries no extra factor


CHI = ChiralSusceptibility()
M0 = ChiralMoment()


def sma_series(m0, chi, order):
    """E_SMA = m_0 / m_{-1} = 2*m_0 / (chi_c/N), as a power series."""
    a = [2 * F(c) for c in m0][:order + 1]
    b = [F(c) for c in chi][:order + 1]
    return series_mul(a, series_inverse(b, order), order)
