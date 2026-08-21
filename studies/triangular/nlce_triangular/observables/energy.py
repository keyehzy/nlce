"""Mott ground-state energy and the one-quasiparticle dispersions.

Per cluster this evaluates three things at once, because they come from the
same perturbation theory and the same cluster: the ground-state energy series
E, and the Bloch effective Hamiltonians Hp (one extra boson) and Hh (one boson
removed).  Summed back onto the lattice they give E/N and the real-space
hopping amplitudes Hp(r), Hh(r), whose Fourier transforms are the particle and
hole dispersions and hence the charge gap

    Delta(q) = omega_p(q) + omega_h(-q) .
"""

import math
from fractions import Fraction as F

from nlce.core.graphs import edges_from_cert
from nlce_triangular.pt import Cluster
from nlce.expansion.cumulant import Shape, TableShape
from nlce.expansion.engine import Observable
from nlce_triangular.observables.fourier import cos_transform, cos_transform_exact

ZERO = F(0)

GAMMA = (0.0, 0.0)
KPT = (4.0 * math.pi / 3.0, 0.0)


def kernel(cert, order, v):
    """E, Hp and Hh series of one graph class."""
    nv, edges = edges_from_cert(cert)
    cl = Cluster(nv, edges, v=v)
    hp = cl.heff_series(order, +1)
    hh = cl.heff_series(order, -1)
    return {"E": cl.gs_series(order),
            "Hp": {(u, w): hp[u][w] for u in range(nv) for w in range(nv)},
            "Hh": {(u, w): hh[u][w] for u in range(nv) for w in range(nv)}}


class _EnergyShape(Shape):
    """A series (E) travelling together with two site-pair tables (Hp, Hh)."""

    _table = TableShape(include_diagonal=True)

    def start(self, raw, nv, edges, order):
        W = {"E": list(raw["E"]),
             "Hp": self._table.start(raw["Hp"], nv, edges, order),
             "Hh": self._table.start(raw["Hh"], nv, edges, order)}
        # H_eff is measured from the Mott state, whose amplitude to stay put is
        # 1 at zeroth order; removing it here makes the weights vanish with
        # cluster size as the linked-cluster theorem requires
        for u in range(nv):
            W["Hp"][(u, u)][0] -= 1
        return W

    def subtract(self, target, source, pairs, order, count=1):
        te, se = target["E"], source["E"]
        for k in range(order + 1):
            if se[k]:
                te[k] -= count * se[k] if count != 1 else se[k]
        for name in ("Hp", "Hh"):
            self._table.subtract(target[name], source[name], pairs, order,
                                 count)


class Energy(Observable):
    name = "gap"
    kernel = "nlce_triangular.observables.energy:kernel"
    shape = _EnergyShape()

    def reliable_order(self, kind, size):
        # a bond cluster first contributes at x^(its bond count); a site
        # cluster of s sites has at least s-1 bonds, so it starts at x^(s-1)
        return size if kind.name == "bond" else size - 1

    def exact_order(self, kind, size, v):
        if kind.name == "site" or F(v) == 0:
            return self.reliable_order(kind, size)
        # measured deficit of the bond expansion at V != 0: the weights stop
        # vanishing at x^nbonds, leaving ceil((n+2)/2) good coefficients
        return -(-(size + 2) // 2) - 1

    def assemble(self, kind, lat, geo, weights, order):
        EN = [ZERO] * (order + 1)
        for cert, mult in geo["mult"].items():
            w = weights[cert]["E"]
            for k in range(order + 1):
                if w[k]:
                    EN[k] += mult * w[k]

        Hp, Hh = {}, {}
        for cd, dd in geo["accp"].items():
            sp = [ZERO] * (order + 1)
            sh = [ZERO] * (order + 1)
            for (cert, a, b), fac in dd.items():
                w = weights[cert]
                wp, wh = w["Hp"][(a, b)], w["Hh"][(a, b)]
                for k in range(order + 1):
                    if wp[k]:
                        sp[k] += fac * wp[k]
                    if wh[k]:
                        sh[k] += fac * wh[k]
            Hp[cd], Hh[cd] = sp, sh
        Hp.setdefault((0, 0), [ZERO] * (order + 1))
        Hh.setdefault((0, 0), [ZERO] * (order + 1))
        Hp[(0, 0)][0] += 1        # restore the zeroth-order on-site amplitude
        return {"EN": EN, "Hp": Hp, "Hh": Hh}


ENERGY = Energy()


# --------------------------------------------------------------------------
# dispersions and the gap
# --------------------------------------------------------------------------

def dispersion_series(lat, Hr, q):
    """Float series of the quasiparticle dispersion eps(q)."""
    return cos_transform(lat, Hr, q)


def dispersion_series_exact(lat, Hr, q):
    """Exact rational dispersion series; q must be Gamma or K."""
    return cos_transform_exact(lat, Hr, q)


def gap_series(lat, res, q=None):
    """Series for the charge gap  Delta(q) = eps_p(q) + eps_h(q).

    Exact when q is Gamma or K, where every phase is a half-integer.
    """
    q = GAMMA if q is None else q
    ep = cos_transform_exact(lat, res["Hp"], q)
    eh = cos_transform_exact(lat, res["Hh"], q)
    return [ep[k] + eh[k] for k in range(len(ep))]
