"""Representative clusters for the PT benchmark.

The benchmark needs a cluster that is expensive for the same reason the real
order-14 run will be expensive, not merely a big one.  Cost in `gs_series` is
set by the size of the reachable basis and by the number of hop terms, so for
each site count we take the *densest* connected site cluster the triangular
lattice admits -- the one with the most induced bonds.  Those are the classes
that dominate a site run's wall time.
"""

import json
import math

from nlce.core.lattice import (TRIANGULAR, induced_bonds, iter_site_clusters,
                              unpack_sites)


def densest_site_clusters(smax, lat=TRIANGULAR):
    """{s: (nsites, edges)} for the most-bonded connected s-site cluster."""
    out = {}
    for s, reps in iter_site_clusters(lat, smax):
        best = None
        for pc in reps:
            sites = unpack_sites(pc)
            bonds = induced_bonds(lat, sites)
            if best is None or len(bonds) > len(best[1]):
                best = (sites, bonds)
        sites, bonds = best
        idx = {u: k for k, u in enumerate(sorted(sites))}
        out[s] = (s, sorted((idx[a], idx[b]) for a, b in bonds))
    return out


def max_bonds(s):
    """Most induced bonds an s-site triangular cluster can have: 3s-ceil(sqrt(12s-3)).

    The extremal-animal bound, used here only to confirm the beam search below
    actually found the densest cluster rather than a local optimum.
    """
    r = math.isqrt(12 * s - 3)
    if r * r < 12 * s - 3:
        r += 1
    return 3 * s - r


def compact_patch(s, lat=TRIANGULAR, width=400):
    """A densest s-site cluster, by beam search instead of enumeration.

    The exact search above costs an order of magnitude more per added site and
    runs out well before the sizes an order-14 run needs.  Pure greedy growth
    is not enough either -- it takes a locally-best site and falls one bond
    short of the hexagon from s=7 on -- so we keep the `width` best partial
    clusters at each size.  The result is checked against `max_bonds`.
    """
    beam = [((0, 0),)]
    for _ in range(s - 1):
        seen, nxt = set(), []
        for sites in beam:
            sset = set(sites)
            for u in sites:
                for w in lat.neighbours(u):
                    if w in sset:
                        continue
                    cand = tuple(sorted(sites + (w,)))
                    key = _translate_key(cand)
                    if key in seen:
                        continue
                    seen.add(key)
                    nxt.append(cand)
        nxt.sort(key=lambda c: -len(induced_bonds(lat, list(c))))
        beam = nxt[:width]
    sites = list(beam[0])
    idx = {u: k for k, u in enumerate(sorted(sites))}
    return s, sorted((idx[a], idx[b]) for a, b in induced_bonds(lat, sites))


def _translate_key(sites):
    a0, b0 = sites[0]
    return tuple(sorted((a - a0, b - b0) for a, b in sites))


def check(smax, exact_to=10):
    """Beam search against the enumerated densest cluster and the known bound."""
    exact = densest_site_clusters(min(smax, exact_to))
    rows = []
    for s in range(1, smax + 1):
        ne = len(exact[s][1]) if s <= exact_to else None
        nb = len(compact_patch(s)[1])
        rows.append((s, ne, nb, max_bonds(s)))
    return rows


def dump(smax=16, path=None):
    blob = {}
    for s in range(1, smax + 1):
        nv, edges = compact_patch(s)
        blob[str(s)] = {"nsites": nv, "edges": edges}
    if path:
        with open(path, "w") as fh:
            fh.write(json.dumps(blob, indent=1))
    return blob


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        for s, ne, nb, mx in check(int(sys.argv[2])):
            tag = "ok" if nb == mx else "BELOW BOUND"
            if ne is not None and ne != nb:
                tag = "MISMATCH vs enumeration"
            print("s=%-3d enumerated=%-4s beam=%-3d bound=%-3d %s"
                  % (s, ne if ne is not None else "-", nb, mx, tag))
        raise SystemExit
    smax = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    blob = dump(smax, sys.argv[2] if len(sys.argv) > 2 else None)
    for s in sorted(blob, key=int):
        print("s=%-3s bonds=%d" % (s, len(blob[s]["edges"])))
