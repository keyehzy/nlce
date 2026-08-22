"""Equal-time structure factor S(q) from the one-body correlator.

Per cluster this is the table of  < b^dag_u b_w + b^dag_w b_u >  over site
pairs, obtained by Hellmann-Feynman as dE/dJ for a source on the pair -- which
is what makes the linked-cluster theorem applicable to it.  Summed over
displacements it gives S(r), and its cosine transform is S(q).
"""

from fractions import Fraction as F

from nlce.core.graphs import edges_from_cert
from nlce_triangular.pt import Cluster
from nlce.expansion.cumulant import TableShape
from nlce.expansion.engine import Observable
from nlce_triangular.observables.fourier import cos_transform_exact

ZERO = F(0)


def kernel(cert, order, v):
    """Correlator series for every ordered site pair of one graph class."""
    nv, edges = edges_from_cert(cert)
    return Cluster(nv, edges, v=v).corr_series(order)


class StructureFactor(Observable):
    name = "sq"
    kernel = "nlce_triangular.observables.structure:kernel"
    #: the (u,u) entry is an occupation, not a correlator, and is excluded
    shape = TableShape(include_diagonal=False)

    def reliable_order(self, kind, size):
        """As for the energy: S(r) is built from the same cluster weights."""
        return size if kind.name == "bond" else size - 1

    def exact_order(self, kind, size, v):
        if kind.name == "site" or F(v) == 0:
            return self.reliable_order(kind, size)
        return -(-(size + 2) // 2) - 1

    def assemble(self, kind, lat, geo, weights, order):
        S = {}
        for cd, dd in geo["accp"].items():
            if cd == (0, 0):
                continue
            s = [ZERO] * (order + 1)
            for (cert, a, b), fac in dd.items():
                if a == b:
                    continue
                ws = weights[cert][(a, b)]
                for k in range(order + 1):
                    if ws[k]:
                        s[k] += fac * ws[k]
            S[cd] = s
        return {"S": S}


SQ = StructureFactor()


def sq_series(lat, res, q):
    """S(q) = 3 + sum_{r != 0} S(r) cos(q.r)  (exact rational at Gamma / K).

    The 3 is the on-site term: n=1 in the Mott state, plus the doublon-holon
    pair amplitude already contained in the normalisation.
    """
    out = cos_transform_exact(lat, res["S"], q)
    out[0] += 3
    return out
