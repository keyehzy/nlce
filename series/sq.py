"""Equal-time structure factor  S(q) = sum_r e^{iq.r} <b+_r b_0 + b_r b+_0>
by linked-cluster expansion.

S(q) is Elstner & Monien's second independent probe of the Mott transition:
it diverges at the same critical coupling as the charge gap.  For the
frustrated model the relevant wavevector is K, not Gamma.

The on-site term is exactly 3 at unit filling (2<n_0>+1 with <n_0> = 1), so
only r != 0 needs the cluster expansion.
"""

import math
import os
import pickle
import time
from fractions import Fraction as F

from graphs import edges_from_cert, graph_key
from lattice import TRIANGULAR, connected, sites_of, _apply
from lce import CACHE, CHECKPOINT_EVERY, atomic_dump, default_nproc, geometry
from pt import Cluster

ZERO = F(0)

_JOB = {}


def _init(order, v):
    _JOB["order"], _JOB["v"] = order, v


def compute_graph(cert, order=None, v=None):
    if order is None:
        order, v = _JOB["order"], _JOB["v"]
    nv, edges = edges_from_cert(cert)
    cl = Cluster(nv, edges, v=v)
    return cert, cl.corr_series(order)


def run_sq(order, v=0, lat=TRIANGULAR, nproc=None, verbose=True):
    v = F(v)
    t0 = time.time()
    geo = geometry(order, lat, verbose=verbose)
    classes = geo["classes"]

    tag = "%s_o%d_v%s" % (lat.name, order, str(v).replace("/", "over"))
    cfile = os.path.join(CACHE, "sq_%s.pkl" % tag)
    raw = {}
    if os.path.exists(cfile):
        with open(cfile, "rb") as f:
            raw = pickle.load(f)
    todo = sorted([c for c in classes if c not in raw],
                  key=lambda c: (-classes[c], c))
    if todo:
        if verbose:
            print("[%6.1fs] S(q) PT for %d classes (v=%s)"
                  % (time.time() - t0, len(todo), v), flush=True)
        if nproc is None:
            nproc = default_nproc()
        if nproc > 1:
            import multiprocessing as mp
            with mp.Pool(nproc, initializer=_init, initargs=(order, v)) as pool:
                done = 0
                for cert, s in pool.imap_unordered(compute_graph, todo,
                                                   chunksize=1):
                    raw[cert] = s
                    done += 1
                    if done % CHECKPOINT_EVERY == 0:
                        atomic_dump(raw, cfile)
                    if verbose and done % 20 == 0:
                        print("[%6.1fs]   %d/%d" % (time.time() - t0, done,
                                                    len(todo)), flush=True)
        else:
            done = 0
            for cert in todo:
                raw[cert] = compute_graph(cert, order, v)[1]
                done += 1
                if done % CHECKPOINT_EVERY == 0:
                    atomic_dump(raw, cfile)
        atomic_dump(raw, cfile)

    # subcluster subtraction
    weights = {}
    for cert in sorted(classes, key=lambda c: (classes[c], c)):
        nv, edges = edges_from_cert(cert)
        W = {k: list(vv) for k, vv in raw[cert].items()}
        n = len(edges)
        for mask in range(1, (1 << n) - 1):
            sub = [edges[i] for i in range(n) if mask >> i & 1]
            if not connected(sub):
                continue
            sverts = sorted(sites_of(sub))
            cert2, m2 = graph_key(sverts, sub)
            w2 = weights[cert2]
            for u in sverts:
                for w in sverts:
                    if u == w:
                        continue
                    src = w2[(m2[u], m2[w])]
                    tgt = W[(u, w)]
                    for k in range(order + 1):
                        tgt[k] -= src[k]
        weights[cert] = W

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
    return {"order": order, "v": v, "S": S}


def sq_series(lat, res, q):
    """S(q) = 3 + sum_{r != 0} S(r) cos(q.r)  (exact rational at Gamma / K)."""
    n = res["order"] + 1
    out = [ZERO] * n
    out[0] += 3
    for cd, s in res["S"].items():
        seen = set()
        for m in lat.pointgroup:
            r = _apply(m, cd)
            if r in seen:
                continue
            seen.add(r)
            x = r[0] * lat.e1[0] + r[1] * lat.e2[0]
            y = r[0] * lat.e1[1] + r[1] * lat.e2[1]
            c = math.cos(q[0] * x + q[1] * y)
            cr = F(round(c * 2), 2)
            if abs(float(cr) - c) > 1e-8:
                raise ValueError("phase not half-integral at r=%r" % (r,))
            for k in range(n):
                if s[k]:
                    out[k] += cr * s[k]
    return out
