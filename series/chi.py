"""Static chiral (bond-current) susceptibility of the frustrated triangular
Bose-Hubbard model by linked-cluster expansion.

Order parameter.  Condensation at K = (4pi/3, 0) produces the bond-current
pattern  J_{p->q} = sin(K.(r_q-r_p)).  With the three-sublattice label
    l(a,b) = (2a + b) mod 3
this is simply  S(p->q) = +1 if l(q) = l(p)+1 (mod 3), else -1, so

    j = sum_{<pq>} S(p->q) * i ( b^dag_p b_q - b^dag_q b_p ).

j is odd under the 60 degree rotation and under inversion, and odd under time
reversal: it is exactly the point-group-odd, T-odd chiral channel.  (Under the
mirror about the a1 axis the whole pattern is invariant; under C6 it changes
sign.)  Since chi is quadratic in j, every point-group image of a cluster
carries the same weight.

Susceptibility.  With H = H0 + x T + g K  (K = -i j real and antisymmetric),
E(x,g) is real-analytic and the coefficient c2 of g^2 gives

    chi_c / N = 2 * c2 .
"""

import os
import pickle
import time
from fractions import Fraction as F

from graphs import automorphisms, edges_from_cert, graph_key
from lattice import (TRIANGULAR, connected, iter_clusters, orbit_size,
                     sites_of, unpack)
from lce import (CACHE, CHECKPOINT_EVERY, _sub_bondsets, atomic_dump,
                 default_nproc)
from pt import Cluster

ZERO = F(0)


def sublattice(s):
    return (2 * s[0] + s[1]) % 3


def sgn(p, q):
    """+1 if l(q) = l(p)+1 (mod 3), else -1."""
    return 1 if (sublattice(q) - sublattice(p)) % 3 == 1 else -1


def canon_pattern(cert, ed):
    """Canonical current pattern of a decorated graph.

    `ed` maps each canonical edge (i,j), i<j, to its sign.  The canonical
    vertex labelling is only unique up to Aut(G), and chi is even under a
    global sign flip, so we minimise over both.
    """
    nv, edges = edges_from_cert(cert)
    best = None
    for perm in automorphisms(nv, edges):
        d = {}
        for (i, j), s in ed.items():
            a, b = perm[i], perm[j]
            d[(a, b) if a < b else (b, a)] = s if a < b else -s
        pat = tuple(d[e] for e in sorted(d))
        for sign in (1, -1):
            cand = tuple(sign * z for z in pat)
            if best is None or cand < best:
                best = cand
    return best


def _decorate(cert, m, bonds, signs):
    ed = {}
    for (p, q), s in zip(bonds, signs):
        i, j = m[p], m[q]
        if i > j:
            i, j = j, i
            s = -s
        ed[(i, j)] = s
    return (cert, canon_pattern(cert, ed))


def cluster_key(sites, bonds):
    """(certificate, canonical current pattern) of an embedded cluster."""
    cert, m = graph_key(sites, bonds)
    return _decorate(cert, m, bonds, [sgn(p, q) for p, q in bonds])


def sub_key(edges, pat, subidx):
    """Key of the sub-bond-set given by the indices `subidx`."""
    sub = [edges[i] for i in subidx]
    sverts = sorted(sites_of(sub))
    cert2, m2 = graph_key(sverts, sub)
    return _decorate(cert2, m2, sub, [pat[i] for i in subidx]), sub


# --------------------------------------------------------------------------

def geometry_chi(order, lat=TRIANGULAR, verbose=True, require_cached=None):
    os.makedirs(CACHE, exist_ok=True)
    gfile = os.path.join(CACHE, "geomchi_%s_o%d.pkl" % (lat.name, order))
    if os.path.exists(gfile):
        with open(gfile, "rb") as f:
            return pickle.load(f)
    if require_cached is None:
        require_cached = os.environ.get("LCE_REQUIRE_GEOMETRY") == "1"
    if require_cached:
        raise RuntimeError(
            "chi geometry cache %s is missing and LCE_REQUIRE_GEOMETRY is set; "
            "run the geometry job for order %d first" % (gfile, order))
    t0 = time.time()
    mult = {}
    nb = {}
    counts = []
    # streamed order by order: only two consecutive orders are ever resident
    for n, packed in iter_clusters(lat, order):
        counts.append(len(packed))
        for pc in packed:
            bl = unpack(pc)
            sts = sorted(sites_of(bl))
            key = cluster_key(sts, bl)
            mult[key] = mult.get(key, 0) + orbit_size(lat, bl)
            nb[key] = n
        if verbose:
            print("[%6.1fs]   order %d: %d clusters, %d keys"
                  % (time.time() - t0, n, len(packed), len(mult)), flush=True)
    if verbose:
        print("[%6.1fs] chi geometry: clusters %s" % (time.time() - t0, counts),
              flush=True)
    geo = {"order": order, "mult": mult, "nbonds": nb}
    atomic_dump(geo, gfile)
    return geo


_JOB = {}


def _init(order, v):
    _JOB["order"], _JOB["v"] = order, v


def compute_key(key, order=None, v=None):
    """g^2 coefficient series of the cluster ground-state energy."""
    if order is None:
        order, v = _JOB["order"], _JOB["v"]
    cert, pat = key
    nv, edges = edges_from_cert(cert)
    cl = Cluster(nv, edges, v=v)
    extras = [[(pat[i], -pat[i]) for i in range(len(edges))]]
    out = cl.gs_series_multi(order, extras, maxdeg=2)
    return key, out[(2,)]


def run_chi(order, v=0, lat=TRIANGULAR, nproc=None, verbose=True):
    v = F(v)
    t0 = time.time()
    geo = geometry_chi(order, lat, verbose=verbose)
    mult, nbonds = geo["mult"], geo["nbonds"]

    tag = "%s_o%d_v%s" % (lat.name, order, str(v).replace("/", "over"))
    cfile = os.path.join(CACHE, "chi_%s.pkl" % tag)
    raw = {}
    if os.path.exists(cfile):
        with open(cfile, "rb") as f:
            raw = pickle.load(f)
    todo = sorted([k for k in mult if k not in raw],
                  key=lambda k: (-nbonds[k], k))
    if todo:
        if verbose:
            print("[%6.1fs] chi PT for %d decorated classes (v=%s)"
                  % (time.time() - t0, len(todo), v), flush=True)
        if nproc is None:
            nproc = default_nproc()
        if nproc > 1:
            import multiprocessing as mp
            with mp.Pool(nproc, initializer=_init, initargs=(order, v)) as pool:
                done = 0
                for k, s in pool.imap_unordered(compute_key, todo, chunksize=4):
                    raw[k] = s
                    done += 1
                    if done % CHECKPOINT_EVERY == 0:
                        atomic_dump(raw, cfile)
                    if verbose and done % 200 == 0:
                        print("[%6.1fs]   %d/%d" % (time.time() - t0, done,
                                                    len(todo)), flush=True)
        else:
            done = 0
            for k in todo:
                raw[k] = compute_key(k, order, v)[1]
                done += 1
                if done % CHECKPOINT_EVERY == 0:
                    atomic_dump(raw, cfile)
        atomic_dump(raw, cfile)

    # subcluster subtraction
    weights = {}
    for key in sorted(mult, key=lambda k: (nbonds[k], k)):
        cert, pat = key
        nv, edges = edges_from_cert(cert)
        W = list(raw[key])
        n = len(edges)
        for mask in range(1, (1 << n) - 1):
            idx = [i for i in range(n) if mask >> i & 1]
            sub = [edges[i] for i in idx]
            if not connected(sub):
                continue
            k2, _ = sub_key(edges, pat, idx)
            w2 = weights[k2]
            for m in range(order + 1):
                W[m] -= w2[m]
        weights[key] = W

    chi = [ZERO] * (order + 1)
    for key, m in mult.items():
        w = weights[key]
        for k in range(order + 1):
            if w[k]:
                chi[k] += 2 * m * w[k]
    if verbose:
        print("[%6.1fs] chi assembled" % (time.time() - t0), flush=True)
    return {"order": order, "v": v, "chi": chi}
