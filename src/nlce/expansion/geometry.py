"""Lattice geometry: which classes occur, and with what multiplicity.

Geometry is independent of the coupling and of the observable's perturbation
theory, so it is built once per (lattice, kind, size, classifier) and cached; a
sweep over six values of V/U reuses one build.

Every geometry carries the same two maps:

  keys   class key -> the cluster size at which the class first appears, which
         fixes the order the subtraction must run in
  mult   class key -> how many translation-classes of cluster fall in it

and, when the observable needs to resolve a *pair* of sites rather than just a
cluster, a third:

  accp   canonical displacement -> {(key, a, b): weight}, the embedding count
         for a pair of sites at that displacement sitting on canonical vertices
         a and b.  This is what turns cluster weights into H(r) or S(r).

`accp` is much the largest part, and observables that only ever sum over whole
clusters (the chiral channel) skip it.

`subtractions` below caches the other half of the geometry: which classes the
subclusters of each class fall into.  That is what the cumulant step needs, and
it too depends only on (lattice, kind, size, classifier), so a sweep over six
values of V/U works it out once instead of six times.
"""

import time
from fractions import Fraction as F

from nlce.core.graphs import edges_from_cert
from nlce.core.lattice import canon_disp, disp_orbit_size
from nlce.expansion import cache
from nlce.expansion.cumulant import subtraction_list

ZERO = F(0)


def geometry(kind, size, lat, classifier, pairs=True, verbose=True):
    """Cached geometry for one (kind, size, lattice, classifier)."""
    path = cache.cache_path(
        "geom_%s_%s_%s_%s%s.pkl"
        % (classifier.tag, kind.name, lat.name, kind.size_tag(size),
           "" if pairs else "_nopairs"))
    return cache.cached(
        path, lambda: _build(kind, size, lat, classifier, pairs, verbose),
        label="%s %s geometry" % (kind.name, classifier.tag))


def _build(kind, size, lat, classifier, pairs, verbose):
    t0 = time.time()
    keys, mult, counts = {}, {}, []
    accp = {} if pairs else None
    for level, clusters in kind.stream(lat, size):
        counts.append(len(clusters))
        for sts, bonds, orbit in clusters:
            key, m = classifier.key(sts, bonds)
            keys.setdefault(key, level)
            mult[key] = mult.get(key, 0) + orbit
            if pairs:
                _accumulate_pairs(accp, lat, sts, m, key, orbit)
        if verbose:
            print("[%6.1fs]   %s %d done (%d clusters, %d classes)"
                  % (time.time() - t0, kind.size_word, level, len(clusters),
                     len(keys)), flush=True)
    if verbose:
        print("[%6.1fs] %s clusters %s"
              % (time.time() - t0, kind.name, counts), flush=True)
    return {"kind": kind.name, "size": size, "lattice": lat.name,
            "classifier": classifier.tag, "keys": keys, "mult": mult,
            "accp": accp, "counts": counts}


def _accumulate_pairs(accp, lat, sites, m, key, orbit):
    """Count every ordered site pair of one cluster by its displacement.

    The weight is the cluster's orbit size divided by the orbit size of the
    displacement: the point group is already accounted for once in `orbit`, and
    counting it again for the displacement would double it.
    """
    for u in sites:
        mu = m[u]
        for w in sites:
            d = (w[0] - u[0], w[1] - u[1])
            fac = F(orbit, disp_orbit_size(lat, d))
            dd = accp.setdefault(canon_disp(lat, d), {})
            k = (key, mu, m[w])
            dd[k] = dd.get(k, ZERO) + fac


# --------------------------------------------------------------------------
# the subtraction table: which classes the subclusters of a class fall into
# --------------------------------------------------------------------------

def subtractions(kind, size, lat, classifier, keys, needs_vmap, verbose=True):
    """Cached {key: [(subclass key, pairs, count)]} for one geometry.

    `needs_vmap` comes from the observable's `Shape`.  When it is False the
    list is collapsed to one entry per distinct subclass with a count; when it
    is True each embedding is kept separately, with `pairs` giving the
    (parent vertex, subcluster canonical index) correspondence the pair-
    resolved shapes need.

    Cached separately from `geometry` rather than inside it, so that an
    observable needing only one of the two does not pay for the other.
    """
    path = cache.cache_path(
        "subs_%s_%s_%s_%s_%s.pkl"
        % (classifier.tag, kind.name, lat.name, kind.size_tag(size),
           "vmap" if needs_vmap else "count"))
    return cache.cached(
        path, lambda: _build_subs(kind, classifier, keys, needs_vmap, verbose),
        label="%s %s subtraction table" % (kind.name, classifier.tag))


def _build_subs(kind, classifier, keys, needs_vmap, verbose):
    t0 = time.time()
    pool = {}

    def intern(x):
        """One shared object per distinct value.

        Subclass keys and vertex correspondences repeat heavily across parents,
        and pickle stores a repeated *object* by reference, so interning is
        what keeps the file from being several times larger than it needs.
        """
        return pool.setdefault(x, x)

    subs = {}
    total = 0
    for key in keys:
        nv, edges = edges_from_cert(classifier.cert_of(key))
        lst = [(intern(k2), intern(pairs), c)
               for k2, pairs, c in
               subtraction_list(kind, classifier, key, nv, edges, needs_vmap)]
        subs[key] = lst
        total += len(lst)
    if verbose:
        print("[%6.1fs] %s %s subtraction table: %d classes, %d entries"
              % (time.time() - t0, kind.name, classifier.tag, len(keys),
                 total), flush=True)
    return {"kind": kind.name, "classifier": classifier.tag,
            "needs_vmap": needs_vmap, "subs": subs}
