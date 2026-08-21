"""How large the reachable basis gets, per cluster size and order.

This is the part of the cost that no arithmetic backend can change.  `psi[k]`
is supported on the occupation states reachable from unit filling in k hops,
and the recursion keeps every order resident at once, so the memory floor of a
run is set by these counts alone -- the choice between fmpq, nmod and anything
else only sets the constant in front.

States are packed four bits per site (occupations never approach 15 in the
orders that matter, and a violation is checked for), so a state is one 64-bit
integer for the sizes an order-14 run would use.
"""

import argparse
import json
import os
import time


def reachable(nv, edges, order, cap=None):
    """[n_1..n_order]: states reachable in exactly <= k hops, per k."""
    start = 0
    for i in range(nv):
        start |= 1 << (4 * i)
    seen = {start}
    frontier = [start]
    counts = []
    for k in range(1, order + 1):
        nxt = []
        for st in frontier:
            for i, j in edges:
                si = (st >> (4 * i)) & 15
                sj = (st >> (4 * j)) & 15
                if sj and si < 15:
                    ns = st + (1 << (4 * i)) - (1 << (4 * j))
                    if ns not in seen:
                        seen.add(ns)
                        nxt.append(ns)
                if si and sj < 15:
                    ns = st + (1 << (4 * j)) - (1 << (4 * i))
                    if ns not in seen:
                        seen.add(ns)
                        nxt.append(ns)
        frontier = nxt
        counts.append(len(seen))
        if cap and len(seen) > cap:
            break
    return counts


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites", type=int, nargs="+", default=[9, 11, 12])
    ap.add_argument("--order", type=int, default=14)
    ap.add_argument("--cap", type=int, default=20_000_000,
                    help="stop a size once the basis passes this many states")
    ap.add_argument("--json")
    a = ap.parse_args()

    with open(os.path.join(here, "clusters.json")) as fh:
        blob = json.load(fh)

    out = {}
    for s in a.sites:
        edges = [tuple(e) for e in blob[str(s)]["edges"]]
        t = time.perf_counter()
        counts = reachable(s, edges, a.order, a.cap)
        dt = time.perf_counter() - t
        out[s] = counts
        print("s=%-3d bonds=%-3d %s%s  [%.1fs]"
              % (s, len(edges),
                 " ".join("%d:%d" % (k + 1, c) for k, c in enumerate(counts)),
                 "" if len(counts) == a.order else "  (capped)", dt),
              flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
