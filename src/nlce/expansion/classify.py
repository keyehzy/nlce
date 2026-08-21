"""How clusters are sorted into classes.

Two clusters belong to the same class when the expansion cannot tell them
apart, so that the perturbation theory is done once per class rather than once
per cluster.  What "cannot tell them apart" means depends on the observable:

  plain    the graph certificate alone.  Two clusters with the same abstract
           graph have the same energy, the same effective Hamiltonians and the
           same correlators.

  signed   the certificate together with a canonical *bond sign pattern*.  An
           observable built from a signed bond sum -- a current, a staggered
           order parameter -- distinguishes embeddings that the bare graph
           does not, and merging them would average away the very thing being
           measured.

A `Classifier` is what an observable hands to the pipeline.  The signed one is
parameterised by the sign rule, so the library never needs to know which
pattern a particular model or lattice cares about: that arrives from the study
that defines the observable.
"""

from nlce.core.graphs import automorphisms, edges_from_cert, graph_key


class Classifier:
    """Sorts embedded clusters into classes, and subclusters into theirs.

    `tag` names the class scheme in cache filenames, so two schemes never
    collide on disk.
    """

    tag = None

    def key(self, sites, bonds):
        """(class key, {site: canonical vertex}) of an embedded cluster."""
        raise NotImplementedError

    def cert_of(self, key):
        """The graph certificate inside a class key."""
        raise NotImplementedError

    def subkey(self, key, edges, verts, sub, idx):
        """(class key, vertex map) of one subcluster of `key`.

        `idx` gives the positions of `sub` within `edges`, which is how a
        decoration is carried down to the subcluster.
        """
        raise NotImplementedError


class PlainClassifier(Classifier):
    """Classes are bare graph isomorphism classes."""

    tag = "plain"

    def key(self, sites, bonds):
        return graph_key(sites, bonds)

    def cert_of(self, key):
        return key

    def subkey(self, key, edges, verts, sub, idx):
        return graph_key(verts, sub)


class SignedClassifier(Classifier):
    """Classes are (certificate, canonical sign pattern) pairs.

    `sign(p, q)` returns +-1 for the bond from site p to site q, in lattice
    coordinates.  It is supplied by whoever defines the observable.
    """

    def __init__(self, sign, tag="signed"):
        self.sign = sign
        self.tag = tag

    def key(self, sites, bonds):
        cert, m = graph_key(sites, bonds)
        signs = [self.sign(p, q) for p, q in bonds]
        return decorate(cert, m, bonds, signs), m

    def cert_of(self, key):
        return key[0]

    def subkey(self, key, edges, verts, sub, idx):
        pattern = key[1]
        cert2, m2 = graph_key(verts, sub)
        return decorate(cert2, m2, sub, [pattern[i] for i in idx]), m2


def canon_pattern(cert, ed):
    """Canonical sign pattern of a decorated graph.

    `ed` maps each canonical edge (i,j), i<j, to its sign.  The canonical
    vertex labelling is only unique up to Aut(G), and the observables built on
    this are quadratic in the signed sum -- hence even under a global flip --
    so we minimise over both.
    """
    nv, edges = edges_from_cert(cert)
    best = None
    for perm in automorphisms(nv, edges):
        d = {}
        for (i, j), s in ed.items():
            a, b = perm[i], perm[j]
            d[(a, b) if a < b else (b, a)] = s if a < b else -s
        pat = tuple(d[e] for e in sorted(d))
        for flip in (1, -1):
            cand = tuple(flip * z for z in pat)
            if best is None or cand < best:
                best = cand
    return best


def decorate(cert, m, bonds, signs):
    """(certificate, canonical pattern) from a vertex map and bond signs."""
    ed = {}
    for (p, q), s in zip(bonds, signs):
        i, j = m[p], m[q]
        if i > j:
            i, j = j, i
            s = -s
        ed[(i, j)] = s
    return (cert, canon_pattern(cert, ed))


PLAIN = PlainClassifier()
