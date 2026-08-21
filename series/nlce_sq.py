"""Equal-time structure factor S(q) from site clusters.

The site-cluster counterpart of sq.py, and it shares `nlce.geometry_sites`
outright -- S(q) is assembled from the same `classes`/`accp` tables as the gap,
just from the off-diagonal correlator rather than from Hp/Hh.

Same motivation as `nlce`: V is a bond term of H0 that a bond cluster carries
only on its own bonds, so at v != 0 the bond weights arrive early and an
order-N run is not exact through x^N.  A site cluster carries every induced
lattice bond, which restores the cancellation at any V/U.

RELIABLE ORDER.  `corr_series` gets S(r) by Hellmann-Feynman as dE/dJ for a
source J*(b+_u b_w + h.c.).  The source acts on a *site pair*, not on a cluster
bond, so unlike the chiral current it supplies no free link: every site still
has to be reached by the hopping.  The measured onset is x^(s-1), the same as
the gap, hence

    s sites  ->  S(q) exact through x^(s-1),  at any v.
"""

import os
import pickle
import time
from fractions import Fraction as F

import sq as sqmod
from graphs import edges_from_cert, graph_key
from lattice import TRIANGULAR
from lce import CACHE, CHECKPOINT_EVERY, atomic_dump, default_nproc
from nlce import _verts_connected, _sub_sitesets, geometry_sites

ZERO = F(0)

__all__ = ["run_sq", "reliable_order"]


def reliable_order(nsites):
    """Highest x-power an `nsites`-site S(q) run is exact to, at any v."""
    return nsites - 1


def subtract(raw_c, nv, edges, weights, order):
    """Cumulant of one class's correlator table over induced sub-site-sets."""
    W = {k: list(vv) for k, vv in raw_c.items()}
    for verts, sub in _sub_sitesets(nv, edges):
        cert2, m2 = graph_key(verts, sub)
        w2 = weights[cert2]
        for u in verts:
            for w in verts:
                if u == w:
                    continue
                src = w2[(m2[u], m2[w])]
                tgt = W[(u, w)]
                for k in range(order + 1):
                    tgt[k] -= src[k]
    return W


def run_sq(nsites, v=0, lat=TRIANGULAR, order=None, nproc=None, verbose=True):
    v = F(v)
    if order is None:
        order = reliable_order(nsites)
    t0 = time.time()
    geo = geometry_sites(nsites, lat, verbose=verbose)
    classes = geo["classes"]

    os.makedirs(CACHE, exist_ok=True)
    tag = "%s_s%d_o%d_v%s" % (lat.name, nsites, order,
                              str(v).replace("/", "over"))
    cfile = os.path.join(CACHE, "sqsite_%s.pkl" % tag)
    raw = {}
    if os.path.exists(cfile):
        with open(cfile, "rb") as f:
            raw = pickle.load(f)
    todo = sorted([c for c in classes if c not in raw],
                  key=lambda c: (-classes[c], c))
    if todo:
        if verbose:
            print("[%6.1fs] S(q) PT for %d classes (v=%s), %d already cached"
                  % (time.time() - t0, len(todo), v, len(raw)), flush=True)
        if nproc is None:
            nproc = default_nproc()
        done = 0
        if nproc > 1:
            import multiprocessing as mp
            with mp.Pool(nproc, initializer=sqmod._init,
                         initargs=(order, v)) as pool:
                for cert, s in pool.imap_unordered(sqmod.compute_graph, todo,
                                                   chunksize=1):
                    raw[cert] = s
                    done += 1
                    if done % CHECKPOINT_EVERY == 0:
                        atomic_dump(raw, cfile)
                    if verbose and done % 20 == 0:
                        print("[%6.1fs]   %d/%d" % (time.time() - t0, done,
                                                    len(todo)), flush=True)
        else:
            for cert in todo:
                raw[cert] = sqmod.compute_graph(cert, order, v)[1]
                done += 1
                if done % CHECKPOINT_EVERY == 0:
                    atomic_dump(raw, cfile)
        atomic_dump(raw, cfile)

    weights = {}
    for cert in sorted(classes, key=lambda c: (classes[c], c)):
        nv, edges = edges_from_cert(cert)
        weights[cert] = subtract(raw[cert], nv, edges, weights, order)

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
    if verbose:
        print("[%6.1fs] S(r) assembled" % (time.time() - t0), flush=True)
    return {"order": order, "nsites": nsites,
            "reliable_order": reliable_order(nsites), "v": v, "S": S}
