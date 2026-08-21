"""Linked-cluster (Elstner/Gelfand) expansion for the extended Bose-Hubbard
model on the triangular lattice.

Produces, as exact rational series in x = t/U at fixed v = V/U:

    E_Mott/N                       ground-state energy per site
    Hp(r), Hh(r)                   one-particle / one-hole effective hopping
                                   amplitudes on the infinite lattice
    from which  eps_{p,h}(q) = sum_r H(r) e^{i q.r}.

Clusters are connected bond subsets of the lattice, classified modulo
translation and the point group; all perturbation series are memoised on the
graph-isomorphism certificate.  The purely geometric part (cluster
enumeration, embedding counts) is independent of v and is cached separately
from the v-dependent perturbation series.
"""

import math
import os
import pickle
import time
from fractions import Fraction as F

from graphs import graph_key, edges_from_cert
from lattice import (TRIANGULAR, connected, iter_clusters, orbit_size,
                     sites_of, unpack, _apply)
from pt import Cluster

ZERO = F(0)
# `LCE_CACHE` lets a batch system put the (large) caches on a scratch/parallel
# filesystem instead of next to the source.
CACHE = os.environ.get(
    "LCE_CACHE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"))
# dump the per-graph PT cache every this many completed classes, so that a job
# killed by a walltime limit loses minutes rather than the whole run
CHECKPOINT_EVERY = int(os.environ.get("LCE_CHECKPOINT_EVERY", "50"))


def default_nproc():
    """Worker count: the Slurm allocation if there is one, else the machine.

    `os.cpu_count()` reports every physical core regardless of how many the
    scheduler actually granted, so on a shared node it silently oversubscribes.
    """
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        val = os.environ.get(var)
        if val and val.isdigit() and int(val) > 0:
            return max(1, int(val) - 1)
    return max(1, (os.cpu_count() or 2) - 1)


def atomic_dump(obj, path):
    """Pickle to `path` via a temporary file + rename.

    A plain dump that is interrupted half-way leaves a truncated pickle, which
    on restart is indistinguishable from a corrupt cache and costs the entire
    run.  os.replace is atomic on POSIX.
    """
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _sub_bondsets(edges):
    n = len(edges)
    out = []
    for mask in range(1, (1 << n) - 1):
        sub = [edges[i] for i in range(n) if mask >> i & 1]
        if connected(sub):
            out.append(sub)
    return out


class GraphData:
    __slots__ = ("nv", "edges", "E", "Hp", "Hh")

    def __init__(self, nv, edges, E, Hp, Hh):
        self.nv, self.edges, self.E, self.Hp, self.Hh = nv, edges, E, Hp, Hh


# --------------------------------------------------------------------------
# geometry (v-independent)
# --------------------------------------------------------------------------

def canon_disp(lat, d):
    return min(_apply(m, d) for m in lat.pointgroup)


def disp_orbit_size(lat, d):
    return len({_apply(m, d) for m in lat.pointgroup})


def geometry(order, lat=TRIANGULAR, verbose=True, require_cached=None):
    """Cluster geometry, built once per (lattice, order) and cached.

    `require_cached` (or LCE_REQUIRE_GEOMETRY=1) refuses to build it.  Array
    jobs set this so that a missing geometry fails one task immediately instead
    of having every task rebuild the same thing concurrently and race on the
    write.
    """
    os.makedirs(CACHE, exist_ok=True)
    gfile = os.path.join(CACHE, "geom_%s_o%d.pkl" % (lat.name, order))
    if os.path.exists(gfile):
        with open(gfile, "rb") as f:
            return pickle.load(f)
    if require_cached is None:
        require_cached = os.environ.get("LCE_REQUIRE_GEOMETRY") == "1"
    if require_cached:
        raise RuntimeError(
            "geometry cache %s is missing and LCE_REQUIRE_GEOMETRY is set; "
            "run the geometry job for order %d first" % (gfile, order))
    t0 = time.time()
    classes = {}
    multE = {}
    accp = {}
    counts = []
    # streamed order by order: only two consecutive orders are ever resident
    for n, packed in iter_clusters(lat, order):
        counts.append(len(packed))
        for pc in packed:
            bl = unpack(pc)
            sts = sorted(sites_of(bl))
            cert, m = graph_key(sts, bl)
            classes.setdefault(cert, n)
            osz = orbit_size(lat, bl)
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
            print("[%6.1fs]   order %d done (%d clusters, %d classes)"
                  % (time.time() - t0, n, len(packed), len(classes)), flush=True)
    if verbose:
        print("[%6.1fs] lattice clusters %s" % (time.time() - t0, counts),
              flush=True)
    geo = {"order": order, "lattice": lat.name, "classes": classes,
           "multE": multE, "accp": accp}
    atomic_dump(geo, gfile)
    return geo


# --------------------------------------------------------------------------
# per-class perturbation series (v-dependent)
# --------------------------------------------------------------------------

_JOB = {}


def _init_job(order, v):
    _JOB["order"] = order
    _JOB["v"] = v


def compute_graph(cert, order=None, v=None):
    if order is None:
        order, v = _JOB["order"], _JOB["v"]
    nv, edges = edges_from_cert(cert)
    cl = Cluster(nv, edges, v=v)
    E = cl.gs_series(order)
    hp = cl.heff_series(order, +1)
    hh = cl.heff_series(order, -1)
    Hp = {(u, w): hp[u][w] for u in range(nv) for w in range(nv)}
    Hh = {(u, w): hh[u][w] for u in range(nv) for w in range(nv)}
    return cert, GraphData(nv, edges, E, Hp, Hh)


def subtract(gd, weights, order):
    nv, edges = gd.nv, gd.edges
    WE = list(gd.E)
    WHp = {k: list(vv) for k, vv in gd.Hp.items()}
    WHh = {k: list(vv) for k, vv in gd.Hh.items()}
    for u in range(nv):
        WHp[(u, u)][0] -= 1
    for sub in _sub_bondsets(edges):
        sverts = sorted(sites_of(sub))
        cert2, m2 = graph_key(sverts, sub)
        w2 = weights[cert2]
        for k in range(order + 1):
            WE[k] -= w2.E[k]
        for u in sverts:
            a = m2[u]
            for w in sverts:
                b = m2[w]
                sp, sh = w2.Hp[(a, b)], w2.Hh[(a, b)]
                tp, th = WHp[(u, w)], WHh[(u, w)]
                for k in range(order + 1):
                    tp[k] -= sp[k]
                    th[k] -= sh[k]
    return GraphData(nv, edges, WE, WHp, WHh)


def run(order, v=0, lat=TRIANGULAR, nproc=None, verbose=True):
    v = F(v)
    t0 = time.time()
    geo = geometry(order, lat, verbose=verbose)
    classes = geo["classes"]

    os.makedirs(CACHE, exist_ok=True)
    tag = "%s_o%d_v%s" % (lat.name, order, str(v).replace("/", "over"))
    cfile = os.path.join(CACHE, "graphs_%s.pkl" % tag)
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
    return {"order": order, "v": v, "lattice": lat.name,
            "EN": EN, "Hp": Hp, "Hh": Hh}


# --------------------------------------------------------------------------
# dispersions
# --------------------------------------------------------------------------

def expand_to_full(lat, Hr):
    out = {}
    for cd, s in Hr.items():
        for m in lat.pointgroup:
            out[_apply(m, cd)] = s
    return out


def dispersion_series(lat, Hr, q):
    """Float series of eps(q) = sum_r H(r) cos(q.r)."""
    full = expand_to_full(lat, Hr)
    n = len(next(iter(Hr.values())))
    out = [0.0] * n
    for r, s in full.items():
        x = r[0] * lat.e1[0] + r[1] * lat.e2[0]
        y = r[0] * lat.e1[1] + r[1] * lat.e2[1]
        ph = math.cos(q[0] * x + q[1] * y)
        for k in range(n):
            if s[k]:
                out[k] += ph * float(s[k])
    return out


def dispersion_series_exact(lat, Hr, q):
    """Exact rational series for q where all cos(q.r) are half-integers
    (Gamma and K on the triangular lattice)."""
    full = expand_to_full(lat, Hr)
    n = len(next(iter(Hr.values())))
    out = [ZERO] * n
    for r, s in full.items():
        x = r[0] * lat.e1[0] + r[1] * lat.e2[0]
        y = r[0] * lat.e1[1] + r[1] * lat.e2[1]
        c = math.cos(q[0] * x + q[1] * y)
        cr = F(round(c * 2), 2)
        if abs(float(cr) - c) > 1e-8:
            raise ValueError("phase not half-integral at r=%r (%.6f)" % (r, c))
        for k in range(n):
            if s[k]:
                out[k] += cr * s[k]
    return out


GAMMA = (0.0, 0.0)
KPT = (4.0 * math.pi / 3.0, 0.0)


def gap_series(lat, res, q=None):
    """Series for  Delta(q) = eps_p(q) + eps_h(q)  (exact when q is Gamma/K)."""
    q = GAMMA if q is None else q
    ep = dispersion_series_exact(lat, res["Hp"], q)
    eh = dispersion_series_exact(lat, res["Hh"], q)
    return [ep[k] + eh[k] for k in range(len(ep))]
