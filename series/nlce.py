"""Site-cluster (NLC) expansion for the extended Bose-Hubbard model.

Same observables as `lce`: E_Mott/N, Hp(r), Hh(r), hence Delta(q).  The one
difference is what a cluster is.

`lce` expands over *bond* clusters, which is correct at v=0 but degrades once
V != 0: V is a bond term of H0, a cluster carries it only on its own bonds, and
a sub-bond-set need not contain every lattice bond between its own sites.  The
cluster weights then stop vanishing to O(x^nbonds) and an order-N run is no
longer exact through x^N -- measurably so from x^5 at order 8.

Here a cluster is a connected *site* set carrying every induced lattice bond,
so a subcluster carries exactly the induced bonds of its own sites.  A process
confined to a subcluster leaves every other site at n=1, where (n_i-1)(n_j-1)
kills each bond crossing the boundary, so its energy is identical in cluster
and subcluster and cancels in the cumulant.  Every weight then vanishes to
O(x^(s-1)), for E and Hp/Hh alike, at every v:

    s sites  ->  exact through x^(s-1),  independent of v.

Measured: at v = 0, 1/4 and 1/5, all 92 classes up to s=7 have both W.E and
W.Hp/W.Hh vanishing to O(x^(s-1)) exactly -- no deficit, so no staircase.
Cross-checked against the bond expansion where that one is still exact: s=6
reproduces the order-10 bond run's x^0..x^5 at every v.
"""

import os
import pickle
import time
from fractions import Fraction as F

from graphs import graph_key
from lattice import (TRIANGULAR, canon_sites_packed, induced_bonds,
                     iter_site_clusters, site_orbit_size, unpack_sites)
from lce import (CACHE, CHECKPOINT_EVERY, GraphData, ZERO, atomic_dump,
                 canon_disp, compute_graph, default_nproc, disp_orbit_size,
                 _init_job)

__all__ = ["geometry_sites", "run", "reliable_order"]


def reliable_order(nsites):
    """Highest x-power an `nsites`-site run is exact to, at any v."""
    return nsites - 1


# --------------------------------------------------------------------------
# geometry (v-independent)
# --------------------------------------------------------------------------

def geometry_sites(nsites, lat=TRIANGULAR, verbose=True, require_cached=None):
    """Site-cluster geometry, built once per (lattice, nsites) and cached."""
    os.makedirs(CACHE, exist_ok=True)
    gfile = os.path.join(CACHE, "geomsite_%s_s%d.pkl" % (lat.name, nsites))
    if os.path.exists(gfile):
        with open(gfile, "rb") as f:
            return pickle.load(f)
    if require_cached is None:
        require_cached = os.environ.get("LCE_REQUIRE_GEOMETRY") == "1"
    if require_cached:
        raise RuntimeError(
            "site geometry cache %s is missing and LCE_REQUIRE_GEOMETRY is "
            "set; run the geometry job for %d sites first" % (gfile, nsites))
    t0 = time.time()
    classes = {}
    multE = {}
    accp = {}
    counts = []
    for s, packed in iter_site_clusters(lat, nsites):
        counts.append(len(packed))
        for pc in packed:
            sts = sorted(unpack_sites(pc))
            bl = induced_bonds(lat, sts)
            cert, m = graph_key(sts, bl)
            classes.setdefault(cert, s)
            osz = site_orbit_size(lat, sts)
            multE[cert] = multE.get(cert, 0) + osz
            for u in sts:
                mu = m[u]
                for w in sts:
                    d = (w[0] - u[0], w[1] - u[1])
                    cd = canon_disp(lat, d)
                    fac = F(osz, disp_orbit_size(lat, d))
                    key = (cert, mu, m[w])
                    dd = accp.setdefault(cd, {})
                    dd[key] = dd.get(key, ZERO) + fac
        if verbose:
            print("[%6.1fs]   %d sites done (%d clusters, %d classes)"
                  % (time.time() - t0, s, len(packed), len(classes)), flush=True)
    if verbose:
        print("[%6.1fs] site clusters %s" % (time.time() - t0, counts),
              flush=True)
    geo = {"nsites": nsites, "lattice": lat.name, "classes": classes,
           "multE": multE, "accp": accp, "counts": counts}
    atomic_dump(geo, gfile)
    return geo


# --------------------------------------------------------------------------
# subcluster subtraction over induced sub-site-sets
# --------------------------------------------------------------------------

def _verts_connected(verts, edges):
    if len(verts) <= 1:
        return True
    adj = {v: [] for v in verts}
    for u, w in edges:
        adj[u].append(w)
        adj[w].append(u)
    seen = {verts[0]}
    stack = [verts[0]]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen) == len(verts)


def _sub_sitesets(nv, edges):
    """All connected proper induced sub-site-sets (>=1 site).

    Cheaper than the bond-cluster analogue: 2^nv masks rather than
    2^nbonds, and an induced cluster has many more bonds than sites.
    """
    out = []
    for mask in range(1, (1 << nv) - 1):
        verts = [i for i in range(nv) if mask >> i & 1]
        vs = set(verts)
        sub = [(u, w) for (u, w) in edges if u in vs and w in vs]
        if _verts_connected(verts, sub):
            out.append((verts, sub))
    return out


def subtract(gd, weights, order):
    """Cumulant of `gd` against the weights of its induced sub-site-sets."""
    nv, edges = gd.nv, gd.edges
    WE = list(gd.E)
    WHp = {k: list(vv) for k, vv in gd.Hp.items()}
    WHh = {k: list(vv) for k, vv in gd.Hh.items()}
    for u in range(nv):
        WHp[(u, u)][0] -= 1
    for verts, sub in _sub_sitesets(nv, edges):
        cert2, m2 = graph_key(verts, sub)
        w2 = weights[cert2]
        for k in range(order + 1):
            WE[k] -= w2.E[k]
        for u in verts:
            a = m2[u]
            for w in verts:
                b = m2[w]
                sp, sh = w2.Hp[(a, b)], w2.Hh[(a, b)]
                tp, th = WHp[(u, w)], WHh[(u, w)]
                for k in range(order + 1):
                    tp[k] -= sp[k]
                    th[k] -= sh[k]
    return GraphData(nv, edges, WE, WHp, WHh)


# --------------------------------------------------------------------------

def run(nsites, v=0, lat=TRIANGULAR, order=None, nproc=None, verbose=True):
    """Series from site clusters of up to `nsites` sites.

    `order` is how far the per-cluster PT is carried; it defaults to the
    reliable order s-1.  Carrying it further is legitimate but the extra
    coefficients are not converged -- see `reliable_order`.
    """
    v = F(v)
    if order is None:
        order = reliable_order(nsites)
    t0 = time.time()
    geo = geometry_sites(nsites, lat, verbose=verbose)
    classes = geo["classes"]

    os.makedirs(CACHE, exist_ok=True)
    tag = "%s_s%d_o%d_v%s" % (lat.name, nsites, order,
                              str(v).replace("/", "over"))
    cfile = os.path.join(CACHE, "graphsite_%s.pkl" % tag)
    raw = {}
    if os.path.exists(cfile):
        with open(cfile, "rb") as f:
            raw = pickle.load(f)
    todo = sorted([c for c in classes if c not in raw],
                  key=lambda c: (-classes[c], c))
    if todo:
        if verbose:
            print("[%6.1fs] PT for %d graph classes (v=%s), %d already cached"
                  % (time.time() - t0, len(todo), v, len(raw)), flush=True)
        if nproc is None:
            nproc = default_nproc()
        done = 0
        if nproc > 1:
            import multiprocessing as mp
            with mp.Pool(nproc, initializer=_init_job,
                         initargs=(order, v)) as pool:
                for cert, gd in pool.imap_unordered(compute_graph, todo,
                                                    chunksize=1):
                    raw[cert] = gd
                    done += 1
                    if done % CHECKPOINT_EVERY == 0:
                        atomic_dump(raw, cfile)
                    if verbose and done % 20 == 0:
                        print("[%6.1fs]   %d/%d" % (time.time() - t0, done,
                                                    len(todo)), flush=True)
        else:
            for cert in todo:
                raw[cert] = compute_graph(cert, order, v)[1]
                done += 1
                if done % CHECKPOINT_EVERY == 0:
                    atomic_dump(raw, cfile)
        atomic_dump(raw, cfile)
    if verbose:
        print("[%6.1fs] PT done" % (time.time() - t0), flush=True)

    weights = {}
    for cert in sorted(classes, key=lambda c: (classes[c], c)):
        weights[cert] = subtract(raw[cert], weights, order)

    EN = [ZERO] * (order + 1)
    for cert, mult in geo["multE"].items():
        w = weights[cert].E
        for k in range(order + 1):
            if w[k]:
                EN[k] += mult * w[k]

    Hp, Hh = {}, {}
    for cd, dd in geo["accp"].items():
        sp = [ZERO] * (order + 1)
        sh = [ZERO] * (order + 1)
        for (cert, a, b), fac in dd.items():
            w = weights[cert]
            wp, wh = w.Hp[(a, b)], w.Hh[(a, b)]
            for k in range(order + 1):
                if wp[k]:
                    sp[k] += fac * wp[k]
                if wh[k]:
                    sh[k] += fac * wh[k]
        Hp[cd], Hh[cd] = sp, sh
    Hp.setdefault((0, 0), [ZERO] * (order + 1))
    Hh.setdefault((0, 0), [ZERO] * (order + 1))
    Hp[(0, 0)][0] += 1
    if verbose:
        print("[%6.1fs] assembled" % (time.time() - t0), flush=True)
    return {"order": order, "nsites": nsites, "reliable_order": nsites - 1,
            "v": v, "lattice": lat.name, "EN": EN, "Hp": Hp, "Hh": Hh}
