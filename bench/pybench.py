"""Python baseline for the PT benchmark: the ground-state recursion alone.

Runs the same recursion as `nlce_triangular.pt.gs_series` over the same BFS-ordered
basis the C++ benchmark uses, so the two differ in language and arithmetic and
in nothing else.  The rational type is a parameter: `fraction` is the status
quo, `gmpy2` swaps in GMP-backed rationals without changing anything else, and
the gap between them is what pure Python interpreter overhead costs.

Reports the work per phase -- hop, subtract, resolvent -- plus the basis size
and the bit length the exact coefficients reach, which is what decides how many
primes a multimodular run would need.
"""

import argparse
import json
import os
import time
from fractions import Fraction

from nlce_triangular.pt import Cluster


def load_cluster(s, path=None):
    path = path or os.path.join(os.path.dirname(__file__), "clusters.json")
    with open(path) as fh:
        blob = json.load(fh)
    c = blob[str(s)]
    return c["nsites"], [tuple(e) for e in c["edges"]]


def rational_type(name):
    if name == "fraction":
        return Fraction
    if name == "gmpy2":
        import gmpy2
        return gmpy2.mpq
    raise ValueError("unknown rational type %r" % name)


def build_basis(nv, edges, order):
    """BFS layers from unit filling; returns (states, index, layer_end)."""
    start = tuple([1] * nv)
    states = [start]
    index = {start: 0}
    layer_end = [1]
    lo, hi = 0, 1
    for _ in range(order):
        for idx in range(lo, hi):
            st = states[idx]
            for i, j in edges:
                if st[j] > 0:
                    ns = list(st)
                    ns[i] += 1
                    ns[j] -= 1
                    ns = tuple(ns)
                    if ns not in index:
                        index[ns] = len(states)
                        states.append(ns)
                if st[i] > 0:
                    ns = list(st)
                    ns[j] += 1
                    ns[i] -= 1
                    ns = tuple(ns)
                    if ns not in index:
                        index[ns] = len(states)
                        states.append(ns)
        lo, hi = hi, len(states)
        layer_end.append(hi)
    return states, index, layer_end


def build_hops(nv, edges, states, index):
    """CSR hop graph: rows[i] = [(dst, coef), ...]."""
    rows = []
    for st in states:
        row = []
        for i, j in edges:
            if st[j] > 0:
                ns = list(st)
                ns[i] += 1
                ns[j] -= 1
                d = index.get(tuple(ns))
                if d is not None:
                    row.append((d, st[j]))
            if st[i] > 0:
                ns = list(st)
                ns[j] += 1
                ns[i] -= 1
                d = index.get(tuple(ns))
                if d is not None:
                    row.append((d, st[i]))
        rows.append(row)
    return rows


def gs_profile(nv, edges, order, v=0, rat=Fraction):
    """gs_series over a dense BFS-ordered basis: (E, stats, phase times)."""
    v = Fraction(v)
    va, vb = v.numerator, v.denominator
    t_setup = time.perf_counter()
    states, index, layer_end = build_basis(nv, edges, order)
    rows = build_hops(nv, edges, states, index)

    # reciprocals of (E_D - e0), E_D = 0
    rec = [None] * len(states)
    for idx in range(1, len(states)):
        st = states[idx]
        ei = sum(n * (n - 1) // 2 for n in st if n > 1)
        eb = sum((st[i] - 1) * (st[j] - 1) for i, j in edges)
        num = ei * vb + va * eb
        if num == 0:
            raise ZeroDivisionError("degenerate denominator at %r" % (st,))
        rec[idx] = rat(-vb, num)
    t_setup = time.perf_counter() - t_setup

    zero = rat(0)
    psi = [[zero] * layer_end[k] for k in range(order + 1)]
    psi[0][0] = rat(1)
    E = [zero] * (order + 1)
    acc = [zero] * len(states)
    stats = []
    t_hop = t_sub = t_res = 0.0

    t0 = time.perf_counter()
    for k in range(1, order + 1):
        src, lim = layer_end[k - 1], layer_end[k]
        for i in range(lim):
            acc[i] = zero

        t = time.perf_counter()
        pk = psi[k - 1]
        for i in range(src):
            a = pk[i]
            if not a:
                continue
            for d, c in rows[i]:
                acc[d] += a * c
        t_hop += time.perf_counter() - t

        E[k] = acc[0]

        t = time.perf_counter()
        for m in range(1, k):
            em = E[m]
            if not em:
                continue
            pm = psi[k - m]
            for i in range(layer_end[k - m]):
                if pm[i]:
                    acc[i] -= em * pm[i]
        t_sub += time.perf_counter() - t

        t = time.perf_counter()
        acc[0] = zero
        pk = psi[k]
        for i in range(1, lim):
            if acc[i]:
                pk[i] = acc[i] * rec[i]
        t_res += time.perf_counter() - t

        stats.append({"order": k, "basis": lim, "bits": max_bits(psi[k])})

    total = time.perf_counter() - t0
    return E, stats, {"setup": t_setup, "hop": t_hop, "subtract": t_sub,
                      "resolvent": t_res, "total": total,
                      "states": len(states),
                      "entries": sum(len(r) for r in rows)}


def max_bits(vec):
    b = 0
    for amp in vec:
        if amp:
            b = max(b, int(amp.numerator).bit_length(),
                    int(amp.denominator).bit_length())
    return b


def reference(nv, edges, order, v):
    """The library's own gs_series, for cross-checking.

    Since the kernel was ported this is the library's compiled multimodular
    solve rather than a Python recursion, so it is no longer an independent
    check on its own; `gs_profile` over Fraction is the independent one, and
    `studies/triangular/tests/reference_pt.py` is what the study is
    validated against.
    """
    return Cluster(nv, edges, v=Fraction(v)).gs_series(order)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites", type=int, default=9)
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--v", default="0")
    ap.add_argument("--rational", default="fraction",
                    choices=["fraction", "gmpy2"])
    ap.add_argument("--check", action="store_true",
                    help="also run nlce_triangular.pt.gs_series and compare")
    ap.add_argument("--json")
    a = ap.parse_args()

    nv, edges = load_cluster(a.sites)
    v = Fraction(a.v)
    E, stats, p = gs_profile(nv, edges, a.order, v, rational_type(a.rational))

    print("cluster: %d sites, %d bonds   order %d   v=%s   [%s]"
          % (nv, len(edges), a.order, v, a.rational))
    print("basis %d states, %d hop entries" % (p["states"], p["entries"]))
    print("%5s %12s %10s" % ("order", "basis", "max bits"))
    for st in stats:
        print("%5d %12d %10d" % (st["order"], st["basis"], st["bits"]))
    print("setup %.3fs  hop %.3fs  subtract %.3fs  resolvent %.3fs  total %.3fs"
          % (p["setup"], p["hop"], p["subtract"], p["resolvent"], p["total"]))
    for k, c in enumerate(E):
        print("  E[%d] = %s" % (k, Fraction(c)))

    if a.check:
        ref = reference(nv, edges, a.order, v)
        ok = all(Fraction(E[k]) == ref[k] for k in range(a.order + 1))
        print("matches nlce_triangular.pt.gs_series: %s" % ok)
        if not ok:
            raise SystemExit(1)

    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"sites": nv, "bonds": len(edges), "order": a.order,
                       "v": str(v), "rational": a.rational, "parts": p,
                       "stats": stats, "E": [str(Fraction(c)) for c in E]},
                      fh, indent=1)


if __name__ == "__main__":
    main()
