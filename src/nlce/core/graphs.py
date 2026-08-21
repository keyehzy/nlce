"""Canonical labelling of small graphs (individualisation-refinement).

Two lattice clusters with isomorphic bond graphs have identical perturbation
series, so all cluster quantities are memoised on the graph certificate.
"""


def _refine(adj, colors):
    n = len(adj)
    while True:
        sig = []
        for i in range(n):
            sig.append((colors[i], tuple(sorted(colors[j] for j in adj[i]))))
        order = sorted(set(sig))
        newc = {s: k for k, s in enumerate(order)}
        nc = [newc[s] for s in sig]
        if nc == colors:
            return nc
        colors = nc


def _canon_rec(adj, colors, n):
    colors = _refine(adj, colors)
    cells = {}
    for i, c in enumerate(colors):
        cells.setdefault(c, []).append(i)
    target = None
    for c in sorted(cells):
        if len(cells[c]) > 1:
            target = c
            break
    if target is None:
        # discrete: colors is a permutation  vertex -> position
        perm = [0] * n
        for i, c in enumerate(colors):
            perm[i] = c
        cert = _certificate(adj, perm, n)
        return cert, perm
    best = None
    bestperm = None
    for v in cells[target]:
        nc = list(colors)
        # individualise v: give it a colour just below the rest of its cell
        for i in range(n):
            if nc[i] > colors[v] or (nc[i] == colors[v] and i != v):
                nc[i] += 1
        cert, perm = _canon_rec(adj, nc, n)
        if best is None or cert < best:
            best = cert
            bestperm = perm
    return best, bestperm


def _certificate(adj, perm, n):
    """Upper-triangular adjacency bitstring under the relabelling perm."""
    m = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in adj[i]:
            m[perm[i]][perm[j]] = 1
    bits = []
    for i in range(n):
        for j in range(i + 1, n):
            bits.append(m[i][j])
    return (n, tuple(bits))


_CANON_CACHE = {}

#: entries kept before the canonical-labelling memo is dropped and refilled.
#: The subtraction re-canonicalises the *same* few thousand subgraphs over and
#: over, so almost all of the benefit is in the first few thousand entries; the
#: cap is what stops a long run from turning the memo into a leak.
_CANON_CACHE_MAX = 200000


def canonical(nverts, edges):
    """Return (certificate, perm) with perm[v] = canonical index of vertex v.

    Memoised on the edge set: subcluster subtraction asks for the same small
    graphs thousands of times, and the individualisation-refinement below is
    the most expensive thing in that loop.
    """
    ck = (nverts, tuple(sorted(tuple(sorted(e)) for e in edges)))
    got = _CANON_CACHE.get(ck)
    if got is not None:
        return got
    adj = [[] for _ in range(nverts)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    colors = _refine(adj, [0] * nverts)
    cert, perm = _canon_rec(adj, colors, nverts)
    # a tuple, so that a caller cannot mutate what the next caller will read
    got = (cert, tuple(perm))
    if len(_CANON_CACHE) >= _CANON_CACHE_MAX:
        _CANON_CACHE.clear()
    _CANON_CACHE[ck] = got
    return got


def graph_key(sites, bonds):
    """sites: sorted list of lattice sites; bonds: list of (site,site).

    Returns (certificate, {site: canonical_index}).
    """
    idx = {s: i for i, s in enumerate(sites)}
    edges = [(idx[u], idx[v]) for u, v in bonds]
    cert, perm = canonical(len(sites), edges)
    return cert, {s: perm[idx[s]] for s in sites}


_AUT_CACHE = {}


def automorphisms(nverts, edges):
    """All vertex permutations preserving the edge set (backtracking with an
    equitable-partition colour restriction)."""
    key = (nverts, tuple(sorted(tuple(sorted(e)) for e in edges)))
    if key in _AUT_CACHE:
        return _AUT_CACHE[key]
    adj = [set() for _ in range(nverts)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    colors = _refine([sorted(a) for a in adj], [0] * nverts)
    by_color = {}
    for i, c in enumerate(colors):
        by_color.setdefault(c, []).append(i)
    # order vertices so that each new one is adjacent to an assigned one
    order = []
    placed = set()
    while len(order) < nverts:
        nxt = None
        for v in range(nverts):
            if v in placed:
                continue
            if not order or adj[v] & placed:
                nxt = v
                break
        if nxt is None:
            nxt = next(v for v in range(nverts) if v not in placed)
        order.append(nxt)
        placed.add(nxt)

    out = []
    perm = [-1] * nverts
    used = [False] * nverts

    def rec(k):
        if k == nverts:
            out.append(tuple(perm))
            return
        v = order[k]
        for u in by_color[colors[v]]:
            if used[u]:
                continue
            ok = True
            for j in range(k):
                w = order[j]
                if (w in adj[v]) != (perm[w] in adj[u]):
                    ok = False
                    break
            if ok:
                perm[v] = u
                used[u] = True
                rec(k + 1)
                used[u] = False
                perm[v] = -1

    rec(0)
    _AUT_CACHE[key] = out
    return out


def edges_from_cert(cert):
    n, bits = cert
    edges = []
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            if bits[k]:
                edges.append((i, j))
            k += 1
    return n, edges
