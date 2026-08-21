"""Chiral channel (chi_c and m_0) from site clusters.

`chi.py`/`neutral.py` expand over bond clusters and quote a reliable range of
x^0..x^(nb-2): an n-bond cluster contributes from x^(n-2), two of the n links
being supplied free by the two source insertions.  That accounting is right at
v=0 and wrong once V != 0, for the reason set out in `nlce`: V is a bond term
of H0, a bond cluster carries it only on its own bonds, and a sub-bond-set need
not contain every lattice bond between its own sites, so the cumulants stop
vanishing at the assumed order.

Site clusters carry every induced lattice bond, so a subset of sites carries
exactly the induced bonds of that subset and the cancellation is restored.
The measured onset is then uniform: an s-site cluster first contributes at
x^(s-2) -- the two source insertions between them supply one distinct link
rather than two, since the g^2 term must still close back to the reference
state -- so clusters of s+1 sites first reach x^(s-1) and

    s sites  ->  exact through x^(s-2),  at any v.

Measured, chi and m0, v = 0 and 1/4, all 259 decorated classes to s=7: the
first non-zero weight sits at exactly x^(s-2) for every size, with no
v-dependence.  The bond expansion's nb-2 has the same shape but counts bonds,
and holds only at v=0.

Both quantities share this geometry and this subtraction; only the per-cluster
PT differs, so `chi.compute_key` and `neutral.compute_key` are reused as-is.
"""

import os
import pickle
import time
from fractions import Fraction as F

import chi as chimod
import neutral as neutralmod
from graphs import edges_from_cert, graph_key
from lattice import (TRIANGULAR, induced_bonds, iter_site_clusters,
                     site_orbit_size, unpack_sites)
from lce import CACHE, CHECKPOINT_EVERY, atomic_dump, default_nproc
from nlce import _verts_connected

ZERO = F(0)

__all__ = ["geometry_chi_sites", "run_chi", "run_m0", "reliable_order"]


def reliable_order(nsites):
    """Highest x-power an `nsites`-site chiral run is exact to, at any v."""
    return nsites - 2


# --------------------------------------------------------------------------

def geometry_chi_sites(nsites, lat=TRIANGULAR, verbose=True,
                       require_cached=None):
    """Decorated site-cluster geometry: {(cert, current pattern): multiplicity}."""
    os.makedirs(CACHE, exist_ok=True)
    gfile = os.path.join(CACHE, "geomsitechi_%s_s%d.pkl" % (lat.name, nsites))
    if os.path.exists(gfile):
        with open(gfile, "rb") as f:
            return pickle.load(f)
    if require_cached is None:
        require_cached = os.environ.get("LCE_REQUIRE_GEOMETRY") == "1"
    if require_cached:
        raise RuntimeError(
            "chi site geometry cache %s is missing and LCE_REQUIRE_GEOMETRY "
            "is set; run the geometry job for %d sites first" % (gfile, nsites))
    t0 = time.time()
    mult = {}
    ns = {}
    counts = []
    for s, packed in iter_site_clusters(lat, nsites):
        counts.append(len(packed))
        for pc in packed:
            sts = sorted(unpack_sites(pc))
            bl = induced_bonds(lat, sts)
            key = chimod.cluster_key(sts, bl)
            mult[key] = mult.get(key, 0) + site_orbit_size(lat, sts)
            ns[key] = s
        if verbose:
            print("[%6.1fs]   %d sites: %d clusters, %d keys"
                  % (time.time() - t0, s, len(packed), len(mult)), flush=True)
    if verbose:
        print("[%6.1fs] chi site clusters %s" % (time.time() - t0, counts),
              flush=True)
    geo = {"nsites": nsites, "lattice": lat.name, "mult": mult,
           "nsites_of": ns, "counts": counts}
    atomic_dump(geo, gfile)
    return geo


def _sub_key_sites(edges, pat, verts):
    """Decorated key of the induced subcluster on `verts`."""
    vs = set(verts)
    idx = [i for i, (u, w) in enumerate(edges) if u in vs and w in vs]
    sub = [edges[i] for i in idx]
    cert2, m2 = graph_key(sorted(verts), sub)
    return chimod._decorate(cert2, m2, sub, [pat[i] for i in idx])


def _subtract_all(raw, mult, nsites_of, order):
    """Cumulants over induced sub-site-sets, smallest cluster first."""
    weights = {}
    for key in sorted(mult, key=lambda k: (nsites_of[k], k)):
        cert, pat = key
        nv, edges = edges_from_cert(cert)
        W = list(raw[key])
        for mask in range(1, (1 << nv) - 1):
            verts = [i for i in range(nv) if mask >> i & 1]
            vs = set(verts)
            sub = [(u, w) for (u, w) in edges if u in vs and w in vs]
            if not _verts_connected(verts, sub):
                continue
            w2 = weights[_sub_key_sites(edges, pat, verts)]
            for m in range(order + 1):
                W[m] -= w2[m]
        weights[key] = W
    return weights


def _run(which, nsites, v=0, lat=TRIANGULAR, order=None, nproc=None,
         verbose=True):
    v = F(v)
    if order is None:
        order = max(0, reliable_order(nsites))
    t0 = time.time()
    geo = geometry_chi_sites(nsites, lat, verbose=verbose)
    mult, nsites_of = geo["mult"], geo["nsites_of"]

    mod = chimod if which == "chi" else neutralmod
    tag = "%s_s%d_o%d_v%s" % (lat.name, nsites, order,
                              str(v).replace("/", "over"))
    cfile = os.path.join(CACHE, "%ssite_%s.pkl" % (which, tag))
    raw = {}
    if os.path.exists(cfile):
        with open(cfile, "rb") as f:
            raw = pickle.load(f)
    todo = sorted([k for k in mult if k not in raw],
                  key=lambda k: (-nsites_of[k], k))
    if todo:
        if verbose:
            print("[%6.1fs] %s PT for %d decorated classes (v=%s)"
                  % (time.time() - t0, which, len(todo), v), flush=True)
        if nproc is None:
            nproc = default_nproc()
        done = 0
        if nproc > 1:
            import multiprocessing as mp
            with mp.Pool(nproc, initializer=mod._init,
                         initargs=(order, v)) as pool:
                for k, s in pool.imap_unordered(mod.compute_key, todo,
                                                chunksize=4):
                    raw[k] = s
                    done += 1
                    if done % CHECKPOINT_EVERY == 0:
                        atomic_dump(raw, cfile)
                    if verbose and done % 200 == 0:
                        print("[%6.1fs]   %d/%d" % (time.time() - t0, done,
                                                    len(todo)), flush=True)
        else:
            for k in todo:
                raw[k] = mod.compute_key(k, order, v)[1]
                done += 1
                if done % CHECKPOINT_EVERY == 0:
                    atomic_dump(raw, cfile)
        atomic_dump(raw, cfile)

    weights = _subtract_all(raw, mult, nsites_of, order)

    # chi_c/N = 2 * (g^2 coefficient); m_0 = <j^2>/N carries no extra factor
    scale = 2 if which == "chi" else 1
    out = [ZERO] * (order + 1)
    for key, m in mult.items():
        w = weights[key]
        for k in range(order + 1):
            if w[k]:
                out[k] += scale * m * w[k]
    if verbose:
        print("[%6.1fs] %s assembled" % (time.time() - t0, which), flush=True)
    return {"order": order, "nsites": nsites,
            "reliable_order": reliable_order(nsites), "v": v,
            which: out}


def run_chi(nsites, v=0, lat=TRIANGULAR, order=None, nproc=None, verbose=True):
    return _run("chi", nsites, v, lat, order, nproc, verbose)


def run_m0(nsites, v=0, lat=TRIANGULAR, order=None, nproc=None, verbose=True):
    return _run("m0", nsites, v, lat, order, nproc, verbose)
