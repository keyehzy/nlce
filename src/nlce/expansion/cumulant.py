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

WHICH SUBCLUSTERS.  The list of subclusters of a class, and the class each one
falls into, is pure geometry: it depends on the cluster kind and the classifier
and on nothing else -- not on the coupling, not on the observable, not on the
order.  Working it out here means re-canonicalising the same few thousand
subgraphs on every run, which dominates this step, so it is built and cached
once by `expansion.geometry.subtractions` and passed in.  Callers with no
geometry to hand can still let the loop below work it out.

A shape that does not need the vertex correspondence -- one whose value is a
property of the whole cluster rather than of a site pair -- says so with
`needs_vmap = False`, and its table is collapsed to (class, count) pairs: the
same subcluster class typically occurs 2-4 times in one parent, and once
collapsed it is subtracted once with a multiplier instead.
"""

from nlce.core.graphs import edges_from_cert


class Shape:
    """How to start and accumulate a weight of one particular value shape."""

    #: whether `subtract` resolves individual vertices, and so needs `pairs`.
    #: False lets the subtraction table collapse repeats into a count.
    needs_vmap = True

    def start(self, raw, nv, edges, order):
        raise NotImplementedError

    def subtract(self, target, source, pairs, order, count=1):
        """target -= count * source.

        `pairs` is a tuple of (parent vertex, subcluster canonical index) for
        the vertices the subcluster occupies, or None when `needs_vmap` is
        False.  `count` is how many embeddings this one call stands for.
        """
        raise NotImplementedError


class SeriesShape(Shape):
    """A single coefficient list, subtracted term by term."""

    needs_vmap = False

    def start(self, raw, nv, edges, order):
        return list(raw)

    def subtract(self, target, source, pairs, order, count=1):
        if count == 1:
            for k in range(order + 1):
                if source[k]:
                    target[k] -= source[k]
        else:
            for k in range(order + 1):
                if source[k]:
                    target[k] -= count * source[k]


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

    def subtract(self, target, source, pairs, order, count=1):
        diag = self.include_diagonal
        for u, a in pairs:
            for w, b in pairs:
                if u == w and not diag:
                    continue
                src = source[(a, b)]
                tgt = target[(u, w)]
                for k in range(order + 1):
                    if src[k]:
                        tgt[k] -= count * src[k] if count != 1 else src[k]


def subtraction_list(kind, classifier, key, nv, edges, needs_vmap):
    """[(subclass key, pairs, count)] for one class, worked out from scratch.

    The same triples `expansion.geometry.subtractions` caches; see there.
    """
    if needs_vmap:
        out = []
        for verts, sub, idx in kind.subclusters(nv, edges):
            key2, vmap = classifier.subkey(key, edges, verts, sub, idx)
            out.append((key2, tuple((u, vmap[u]) for u in verts), 1))
        return out
    counts = {}
    for verts, sub, idx in kind.subclusters(nv, edges):
        key2, _ = classifier.subkey(key, edges, verts, sub, idx)
        counts[key2] = counts.get(key2, 0) + 1
    return [(k2, None, c) for k2, c in counts.items()]


def cumulants(kind, keys, raw, order, shape, classifier, subs=None):
    """{key: weight} for every key in `keys`, smallest cluster first.

    keys        {key: cluster size}, which fixes the order of evaluation
    raw         {key: raw property}
    classifier  supplies `cert_of` and `subkey`; see `expansion.classify`
    subs        the cached subtraction table from `expansion.geometry`, or None
                to work each class's subclusters out here
    """
    table = None if subs is None else subs["subs"]
    weights = {}
    for key in sorted(keys, key=lambda k: (keys[k], k)):
        nv, edges = edges_from_cert(classifier.cert_of(key))
        W = shape.start(raw[key], nv, edges, order)
        if table is None:
            todo = subtraction_list(kind, classifier, key, nv, edges,
                                    shape.needs_vmap)
        else:
            todo = table[key]
        for key2, pairs, count in todo:
            shape.subtract(W, weights[key2], pairs, order, count)
        weights[key] = W
    return weights
