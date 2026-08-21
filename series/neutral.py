"""Neutral (two-quasiparticle) gap in the chiral channel by spectral moments.

The two-quasiparticle manifold {doublon at i, holon at j} is exactly degenerate
only at V=0: a nearest-neighbour pair sits at U-V.  Rather than build a
quasi-degenerate two-particle effective Hamiltonian we bound the chiral neutral
gap from ground-state quantities alone, which the linked-cluster theorem
handles without modification.

With  w_n = |<n|j|0>|^2  per site and E_n the neutral excitation energies,

    m_0    = <j^2>/N            = sum_n w_n
    m_{-1} = chi_c/(2N)         = sum_n w_n / E_n

and the single-mode (Feynman) estimate

    E_SMA = m_0 / m_{-1}        >=  E_min

is a rigorous *upper bound* on the lowest chiral neutral excitation.  Two
consequences are exact, one-sided statements:

  * E_SMA < Delta_K            =>  a chiral bound state exists below the
                                   two-particle continuum (whose zero-momentum
                                   edge is exactly the charge gap Delta_K),
                                   with binding energy >= Delta_K - E_SMA;
  * E_SMA reaches zero before Delta_K does  =>  the neutral chiral gap closes
                                   first, i.e. a chiral Mott insulator.

m_0 is obtained as dE/dg for H -> H + g*A with A = -K^2 (j = iK, K real
antisymmetric), i.e. as a ground-state expectation value, so an n-bond cluster
contributes from order x^(n-2) exactly as for chi_c; clusters up to nb bonds
determine m_0 through x^(nb-2).  The decorated cluster classes are the same as
for chi_c.
"""

import os
import pickle
import time
from fractions import Fraction as F

import chi as chimod
from graphs import edges_from_cert
from lattice import TRIANGULAR, connected
from lce import CACHE, CHECKPOINT_EVERY, atomic_dump, default_nproc
from pt import Cluster

ZERO = F(0)

_JOB = {}


def _init(order, v):
    _JOB["order"], _JOB["v"] = order, v


def compute_key(key, order=None, v=None):
    """<j^2> series of one decorated cluster class."""
    if order is None:
        order, v = _JOB["order"], _JOB["v"]
    cert, pat = key
    nv, edges = edges_from_cert(cert)
    cl = Cluster(nv, edges, v=v)
    w = [(pat[i], -pat[i]) for i in range(len(edges))]

    def applyA(vec):
        out = cl.apply_hop(cl.apply_hop(vec, weights=w), weights=w)
        return {st: -a for st, a in out.items() if a}

    return key, cl.expect_series(order, applyA)


def run_m0(order, v=0, lat=TRIANGULAR, nproc=None, verbose=True):
    v = F(v)
    t0 = time.time()
    geo = chimod.geometry_chi(order, lat, verbose=verbose)
    mult, nbonds = geo["mult"], geo["nbonds"]

    tag = "%s_o%d_v%s" % (lat.name, order, str(v).replace("/", "over"))
    cfile = os.path.join(CACHE, "m0_%s.pkl" % tag)
    raw = {}
    if os.path.exists(cfile):
        with open(cfile, "rb") as f:
            raw = pickle.load(f)
    todo = sorted([k for k in mult if k not in raw],
                  key=lambda k: (-nbonds[k], k))
    if todo:
        if verbose:
            print("[%6.1fs] m0 PT for %d decorated classes (v=%s)"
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
            k2, _ = chimod.sub_key(edges, pat, idx)
            w2 = weights[k2]
            for m in range(order + 1):
                W[m] -= w2[m]
        weights[key] = W

    m0 = [ZERO] * (order + 1)
    for key, m in mult.items():
        w = weights[key]
        for k in range(order + 1):
            if w[k]:
                m0[k] += m * w[k]
    if verbose:
        print("[%6.1fs] m0 assembled" % (time.time() - t0), flush=True)
    return {"order": order, "v": v, "m0": m0, "reliable_order": order - 2}


def sma_series(m0, chi, order):
    """E_SMA = m_0 / m_{-1} = 2*m_0 / (chi_c/N), as a power series."""
    from pt import _series_inverse, _series_mul
    a = [2 * F(c) for c in m0][:order + 1]
    b = [F(c) for c in chi][:order + 1]
    return _series_mul(a, _series_inverse(b, order), order)
