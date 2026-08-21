"""The one linked-cluster pipeline, parameterised by observable and kind.

    geometry  ->  per-class perturbation theory  ->  cumulants  ->  assembly

Every expansion in this library is that sequence.  An `Observable` supplies the
two ends -- a kernel that evaluates one cluster class, and an assembly rule
that sums the weights back onto the lattice -- plus the shape of the value
flowing between them and the classifier that decides what a class is.  A
`ClusterKind` supplies the enumeration and the notion of subcluster.  Nothing
else varies, so nothing else is written twice.

Observables live outside this library, in the study that defines them; see
`nlce.expansion.classify` for the class-scheme hook and `observables` in any
study package for worked examples.
"""

import time
from fractions import Fraction as F

from nlce.expansion import cache, cumulant, driver, geometry
from nlce.expansion.classify import PLAIN
from nlce.expansion.clusters import KINDS

ZERO = F(0)


class Observable:
    """What to measure, and how to put it back on the lattice.

    Subclasses set `name`, `kernel` (a "module:function" path taking
    (key, order, v)) and `shape`, optionally override `classifier` and
    `needs_pairs`, then implement `assemble` and `reliable_order`.
    """

    name = None
    kernel = None
    shape = None
    #: how clusters are sorted into classes; see `expansion.classify`
    classifier = PLAIN
    #: whether assembly resolves site *pairs* (H(r), S(r)) or whole clusters
    needs_pairs = True
    #: per-class PT is coarse-grained work; small cheap classes batch better
    chunksize = 1
    report_every = 20

    def reliable_order(self, kind, size):
        """Nominal reach of a run of this size: the zero-coupling figure.

        This is what the run claims and what analyses are fitted to.  It
        depends only on the geometry, not on the model parameters.
        """
        raise NotImplementedError

    def exact_order(self, kind, size, v):
        """Reach that actually holds at `v` -- never above `reliable_order`.

        Defaults to the nominal figure; an observable whose expansion degrades
        away from a special point overrides this, and the difference is what
        reports quote beside the fitted series.
        """
        return self.reliable_order(kind, size)

    def default_order(self, kind, size):
        """How far to carry the per-cluster PT when the caller does not say.

        Bond runs go to the bond count; site runs stop at the nominal reliable
        order, since carrying a site run further is legitimate but the extra
        coefficients are not converged.  This is a choice about compute depth,
        so it does not depend on the coupling.
        """
        if kind.name == "bond":
            return size
        return max(0, self.reliable_order(kind, size))

    def assemble(self, kind, lat, geo, weights, order):
        """Lattice sum of the cluster weights: the result payload."""
        raise NotImplementedError


def run(obs, kind, size, v=0, lat=None, order=None, nproc=None, verbose=True):
    """Compute `obs` from `kind` clusters up to `size`, at coupling `v`."""
    if isinstance(kind, str):
        kind = KINDS[kind]
    if lat is None:
        raise ValueError("run() needs a lattice")
    v = F(v)
    if order is None:
        order = obs.default_order(kind, size)
    t0 = time.time()

    geo = geometry.geometry(kind, size, lat, obs.classifier,
                            pairs=obs.needs_pairs, verbose=verbose)
    keys = geo["keys"]

    cfile = cache.cache_path(
        "%s_%s_%s_%s_o%d_v%s.pkl"
        % (obs.name, kind.name, lat.name, kind.size_tag(size), order,
           cache.vtag(v)))
    raw = driver.compute_classes(obs.kernel, keys, order, v, cfile,
                                 nproc=nproc, verbose=verbose,
                                 chunksize=obs.chunksize,
                                 report_every=obs.report_every, t0=t0)

    subs = geometry.subtractions(kind, size, lat, obs.classifier, keys,
                                 obs.shape.needs_vmap, verbose=verbose)
    weights = cumulant.cumulants(kind, keys, raw, order, obs.shape,
                                 obs.classifier, subs=subs)

    payload = obs.assemble(kind, lat, geo, weights, order)
    if verbose:
        print("[%6.1fs] %s assembled" % (time.time() - t0, obs.name),
              flush=True)

    res = {"observable": obs.name, "kind": kind.name, "lattice": lat.name,
           "size": size, "order": order, "v": v,
           "reliable_order": obs.reliable_order(kind, size),
           "exact_order": obs.exact_order(kind, size, v)}
    res.update(payload)
    return res


def build_geometry(obs, kind, size, lat, verbose=True):
    """Build and cache only the geometry `obs` would need.

    Array jobs run this once, then set NLCE_REQUIRE_GEOMETRY=1 so that the
    tasks never race to build the same thing.
    """
    if isinstance(kind, str):
        kind = KINDS[kind]
    geo = geometry.geometry(kind, size, lat, obs.classifier,
                            pairs=obs.needs_pairs, verbose=verbose)
    # the subtraction table is geometry too, and the run needs it: building it
    # here is what lets the tasks set NLCE_REQUIRE_GEOMETRY and never race
    geometry.subtractions(kind, size, lat, obs.classifier, geo["keys"],
                          obs.shape.needs_vmap, verbose=verbose)
    return geo
