"""Subcluster subtraction: raw cluster properties -> cluster weights.

The linked-cluster weight of a cluster is its raw property minus the weights of
all its proper connected subclusters,

    W(c) = P(c) - sum_{c' proper subcluster of c} W(c') ,

evaluated smallest cluster first so every W(c') needed is already known.  The
loop is the same for every observable; what differs is the *shape* of the value
being subtracted, of which there are three:

  series    one list of coefficients per class      (chi_c, m_0)
  table     coefficients per ordered site pair      (S(r))
  graph     a series plus two tables                (E/N together with Hp, Hh)

Each shape is a `Shape` supplying `start` (a fresh mutable weight from the raw
value) and `subtract` (accumulate one subcluster's weight into it), and the
loop below is written once against that pair.
"""

from nlce.core.graphs import edges_from_cert


class Shape:
    """How to start and accumulate a weight of one particular value shape."""

    def start(self, raw, nv, edges, order):
        raise NotImplementedError

    def subtract(self, target, source, verts, vmap, order):
        raise NotImplementedError


class SeriesShape(Shape):
    """A single coefficient list, subtracted term by term."""

    def start(self, raw, nv, edges, order):
        return list(raw)

    def subtract(self, target, source, verts, vmap, order):
        for k in range(order + 1):
            if source[k]:
                target[k] -= source[k]


class TableShape(Shape):
    """Coefficients per ordered pair of sites.

    `include_diagonal` is False for S(r), whose (u,u) entry is not a
    correlator, and True for the effective Hamiltonians, whose diagonal is the
    on-site term.
    """

    def __init__(self, include_diagonal):
        self.include_diagonal = include_diagonal

    def start(self, raw, nv, edges, order):
        return {k: list(v) for k, v in raw.items()}

    def subtract(self, target, source, verts, vmap, order):
        diag = self.include_diagonal
        for u in verts:
            a = vmap[u]
            for w in verts:
                if u == w and not diag:
                    continue
                src = source[(a, vmap[w])]
                tgt = target[(u, w)]
                for k in range(order + 1):
                    if src[k]:
                        tgt[k] -= src[k]


def cumulants(kind, keys, raw, order, shape, classifier):
    """{key: weight} for every key in `keys`, smallest cluster first.

    keys        {key: cluster size}, which fixes the order of evaluation
    raw         {key: raw property}
    classifier  supplies `cert_of` and `subkey`; see `expansion.classify`
    """
    weights = {}
    for key in sorted(keys, key=lambda k: (keys[k], k)):
        nv, edges = edges_from_cert(classifier.cert_of(key))
        W = shape.start(raw[key], nv, edges, order)
        for verts, sub, idx in kind.subclusters(nv, edges):
            key2, vmap = classifier.subkey(key, edges, verts, sub, idx)
            shape.subtract(W, weights[key2], verts, vmap, order)
        weights[key] = W
    return weights
