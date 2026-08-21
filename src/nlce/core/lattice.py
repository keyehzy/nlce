"""Lattices, cluster (bond-animal) enumeration and canonical forms.

Sites are integer pairs (a,b) with real-space position a*e1 + b*e2.
A cluster is a frozenset of bonds; a bond is a sorted pair of sites.
Clusters are classified modulo translation *and* the lattice point group.

MEMORY.  The enumeration is the memory bottleneck of the whole calculation:
the number of clusters grows by ~7.8 per bond, and every one of them must be
retained (in `seen`) to deduplicate.  Held as a `frozenset` of nested tuples a
single 11-bond cluster costs ~2980 bytes, which puts an 11-bond enumeration at
~258 GB.  Internally we therefore store each canonical cluster *packed* as one
signed byte per coordinate, 4 bytes per bond (~77 bytes for 11 bonds, a 39x
reduction), and stream the enumeration order by order so that only two
consecutive orders are ever live.  `canon_packed` reproduces the exact same
canonical representative as `canon`, so classes and counts are unchanged.
"""

from itertools import combinations


class Lattice:
    def __init__(self, name, dirs, pointgroup, e1, e2):
        self.name = name
        self.dirs = dirs                # positive bond directions
        self.pointgroup = pointgroup    # list of 2x2 integer matrices (a,b,c,d)
        self.e1 = e1
        self.e2 = e2
        self._disp_orbits = {}          # displacement -> (representative, size)

    def neighbours(self, s):
        a, b = s
        out = []
        for d in self.dirs:
            out.append((a + d[0], b + d[1]))
            out.append((a - d[0], b - d[1]))
        return out

    def bonds_at(self, s):
        a, b = s
        out = []
        for d in self.dirs:
            t = (a + d[0], b + d[1])
            out.append(bond(s, t))
            t = (a - d[0], b - d[1])
            out.append(bond(s, t))
        return out


def bond(s, t):
    return (s, t) if s <= t else (t, s)


def _apply(m, s):
    a, b = s
    return (m[0] * a + m[1] * b, m[2] * a + m[3] * b)


# ---- point groups (acting on the (a,b) integer coordinates) ---------------
# Triangular lattice: e1=(1,0), e2=(1/2,sqrt3/2).  The 12 elements of D6.
# 60 deg rotation: R(e1)=e2, R(e2)=e2-e1, so (a,b) -> (-b, a+b)
_R6 = (0, -1, 1, 1)
# mirror about the e1 axis:  M = [[1,1],[0,-1]]
_M = (1, 1, 0, -1)


def _mul(p, q):
    return (p[0] * q[0] + p[1] * q[2], p[0] * q[1] + p[1] * q[3],
            p[2] * q[0] + p[3] * q[2], p[2] * q[1] + p[3] * q[3])


def _group(gens):
    G = {(1, 0, 0, 1)}
    frontier = [(1, 0, 0, 1)]
    while frontier:
        nxt = []
        for g in frontier:
            for h in gens:
                x = _mul(g, h)
                if x not in G:
                    G.add(x)
                    nxt.append(x)
        frontier = nxt
    return sorted(G)


TRIANGULAR = Lattice("triangular", [(1, 0), (0, 1), (1, -1)],
                     _group([_R6, _M]), (1.0, 0.0), (0.5, 0.8660254037844386))

SQUARE = Lattice("square", [(1, 0), (0, 1)],
                 _group([(0, -1, 1, 0), (1, 0, 0, -1)]), (1.0, 0.0), (0.0, 1.0))

CHAIN = Lattice("chain", [(1, 0)],
                [(1, 0, 0, 1), (-1, 0, 0, 1)], (1.0, 0.0), (0.0, 1.0))


# --------------------------------------------------------------------------
# canonical form
# --------------------------------------------------------------------------

def sites_of(bonds):
    s = set()
    for u, v in bonds:
        s.add(u)
        s.add(v)
    return s


def canon(lat, bonds):
    """Return (canonical_frozenset, site_map) where site_map sends the sites of
    `bonds` to the sites of the canonical representative."""
    best, best_map = _canon_key(lat, bonds, want_map=True)
    return frozenset(best), best_map


def _canon_key(lat, bonds, want_map=False):
    """The canonical bond tuple (sorted, translated to min-site-at-origin,
    minimised over the point group) and optionally the site map.

    This is the single definition of the canonical representative; `canon`
    and `canon_packed` are two encodings of the same answer.
    """
    best = None
    best_map = None
    for m in lat.pointgroup:
        img = {} if want_map else None
        nb = []
        for u, v in bonds:
            iu = _apply(m, u)
            iv = _apply(m, v)
            if want_map:
                img[u] = iu
                img[v] = iv
            nb.append(bond(iu, iv))
        o = min(sites_of(nb))
        sh0, sh1 = -o[0], -o[1]
        # translation preserves the lexicographic order within a bond, so the
        # pairs stay sorted and only the bond list needs re-sorting
        key = tuple(sorted(((u[0] + sh0, u[1] + sh1),
                            (v[0] + sh0, v[1] + sh1)) for u, v in nb))
        if best is None or key < best:
            best = key
            if want_map:
                best_map = {s: (t[0] + sh0, t[1] + sh1) for s, t in img.items()}
    return best, best_map


# --------------------------------------------------------------------------
# packed cluster encoding: one signed byte per coordinate, 4 bytes per bond
# --------------------------------------------------------------------------

def pack(bonds):
    """Pack a sorted bond tuple/list into `bytes`."""
    ba = bytearray(4 * len(bonds))
    i = 0
    for u, v in bonds:
        ba[i] = u[0] & 0xFF
        ba[i + 1] = u[1] & 0xFF
        ba[i + 2] = v[0] & 0xFF
        ba[i + 3] = v[1] & 0xFF
        i += 4
    return bytes(ba)


def unpack(pc):
    """Inverse of `pack`: returns the sorted list of bonds."""
    out = []
    for i in range(0, len(pc), 4):
        a, b, c, d = pc[i], pc[i + 1], pc[i + 2], pc[i + 3]
        out.append((((a - 256 if a > 127 else a), (b - 256 if b > 127 else b)),
                    ((c - 256 if c > 127 else c), (d - 256 if d > 127 else d))))
    return out


def canon_packed(lat, bonds):
    """Canonical representative of `bonds`, packed.  Same choice as `canon`."""
    best, _ = _canon_key(lat, bonds)
    return pack(best)


# --------------------------------------------------------------------------
# enumeration of connected bond clusters up to N bonds (mod translation+PG)
# --------------------------------------------------------------------------

def iter_clusters(lat, nmax):
    """Yield (n, reps_n) for n = 1..nmax, with reps_n a list of *packed*
    canonical clusters of n bonds.

    Streaming: only the order being yielded and the one being built from it are
    ever live, and the dedup set is per-order (clusters with different bond
    counts can never collide, since the packed length encodes the bond count).
    Callers must consume each order before requesting the next.
    """
    if nmax > 100:
        raise ValueError("packed encoding assumes coordinates fit in a signed "
                         "byte, i.e. nmax <= 100 (got %d)" % nmax)
    cur, seen = [], set()
    for d in lat.dirs:
        pc = canon_packed(lat, [bond((0, 0), d)])
        if pc not in seen:
            seen.add(pc)
            cur.append(pc)
    for n in range(1, nmax + 1):
        yield n, cur
        if n == nmax:
            return
        nxt, seen = [], set()
        for pc in cur:
            bl = unpack(pc)
            cset = set(bl)
            cand = set()
            for s in sites_of(bl):
                for b in lat.bonds_at(s):
                    if b not in cset:
                        cand.add(b)
            for b in sorted(cand):
                cc = canon_packed(lat, bl + [b])
                if cc not in seen:
                    seen.add(cc)
                    nxt.append(cc)
        cur = nxt


def enumerate_clusters(lat, nmax):
    """Return list of lists: reps[n] = list of canonical frozensets with n bonds.

    Backward-compatible materialising wrapper around `iter_clusters`.  It
    rebuilds the memory-hungry frozenset representation, so prefer
    `iter_clusters` for anything beyond ~8 bonds.
    """
    reps = [[] for _ in range(nmax + 1)]
    for n, packed in iter_clusters(lat, nmax):
        reps[n] = [frozenset(unpack(pc)) for pc in packed]
    return reps


def connected(bonds):
    bonds = list(bonds)
    if not bonds:
        return True
    adj = {}
    for u, v in bonds:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    start = bonds[0][0]
    seen = {start}
    stack = [start]
    while stack:
        s = stack.pop()
        for t in adj[s]:
            if t not in seen:
                seen.add(t)
                stack.append(t)
    return len(seen) == len(adj)


def connected_subclusters(bonds):
    """All connected proper sub-bond-sets (>=1 bond) of `bonds`."""
    bl = sorted(bonds)
    n = len(bl)
    out = []
    for k in range(1, n):
        for comb in combinations(range(n), k):
            sub = [bl[i] for i in comb]
            if connected(sub):
                out.append(frozenset(sub))
    return out


def orbit_size(lat, c):
    """Number of distinct translation-classes in the point-group orbit of c."""
    forms = set()
    for m in lat.pointgroup:
        nb = [bond(_apply(m, u), _apply(m, v)) for u, v in c]
        o = min(sites_of(nb))
        sh = (-o[0], -o[1])
        forms.add(frozenset(bond((u[0] + sh[0], u[1] + sh[1]),
                                 (v[0] + sh[0], v[1] + sh[1])) for u, v in nb))
    return len(forms)


# --------------------------------------------------------------------------
# site clusters: connected *site* sets carrying every induced lattice bond
# --------------------------------------------------------------------------
#
# The bond-cluster expansion above puts V (a bond term of H0) only on the bonds
# a cluster happens to contain, so a sub-bond-set need not carry all the lattice
# bonds between its own sites: the 2-bond path 0-1-2 inside a triangle is
# missing (0,2).  A process leaving sites 0 and 2 both off-unity then has a
# different energy in the two, the subtraction fails to cancel, and the cluster
# weight stops vanishing to O(x^nbonds) once v != 0.
#
# A site cluster carries *every* lattice bond between its members, so a subset
# S' of its sites carries exactly the induced bonds of S'.  Any process confined
# to S' leaves the rest at n=1, where (n_i-1)(n_j-1) kills every bond crossing
# the boundary, so its energy is the same in S and in S' and it cancels.

def induced_bonds(lat, sites):
    """Every lattice bond with both endpoints in `sites`, sorted."""
    S = set(sites)
    out = []
    for s in sites:
        for d in lat.dirs:
            t = (s[0] + d[0], s[1] + d[1])
            if t in S:
                out.append(bond(s, t))
    return sorted(out)


def _canon_sites_key(lat, sites):
    """Canonical site tuple: translated to min-site-at-origin, minimised over
    the point group.  The site analogue of `_canon_key`."""
    best = None
    for m in lat.pointgroup:
        img = [_apply(m, s) for s in sites]
        o = min(img)
        sh0, sh1 = -o[0], -o[1]
        key = tuple(sorted((a + sh0, b + sh1) for a, b in img))
        if best is None or key < best:
            best = key
    return best


def pack_sites(sites):
    """Pack a sorted site tuple/list: one signed byte per coordinate."""
    ba = bytearray(2 * len(sites))
    i = 0
    for a, b in sites:
        ba[i] = a & 0xFF
        ba[i + 1] = b & 0xFF
        i += 2
    return bytes(ba)


def unpack_sites(pc):
    """Inverse of `pack_sites`."""
    out = []
    for i in range(0, len(pc), 2):
        a, b = pc[i], pc[i + 1]
        out.append(((a - 256 if a > 127 else a),
                    (b - 256 if b > 127 else b)))
    return out


def canon_sites_packed(lat, sites):
    return pack_sites(_canon_sites_key(lat, sites))


def site_orbit_size(lat, sites):
    """Number of distinct translation-classes in the point-group orbit."""
    forms = set()
    for m in lat.pointgroup:
        img = [_apply(m, s) for s in sites]
        o = min(img)
        sh0, sh1 = -o[0], -o[1]
        forms.add(frozenset((a + sh0, b + sh1) for a, b in img))
    return len(forms)


def iter_site_clusters(lat, smax):
    """Yield (s, reps_s) for s = 1..smax, reps_s a list of *packed* canonical
    connected site sets of s sites.

    Streamed and deduplicated per size exactly as `iter_clusters`; the packed
    length encodes the site count, so sizes cannot collide.  Growth is complete
    because every connected set of s+1 sites has a non-cut site whose removal
    leaves a connected set of s.
    """
    if smax > 100:
        raise ValueError("packed encoding assumes coordinates fit in a signed "
                         "byte, i.e. smax <= 100 (got %d)" % smax)
    cur = [canon_sites_packed(lat, [(0, 0)])]
    for s in range(1, smax + 1):
        yield s, cur
        if s == smax:
            return
        nxt, seen = [], set()
        for pc in cur:
            sl = unpack_sites(pc)
            sset = set(sl)
            cand = set()
            for u in sl:
                for w in lat.neighbours(u):
                    if w not in sset:
                        cand.add(w)
            for w in sorted(cand):
                cc = canon_sites_packed(lat, sl + [w])
                if cc not in seen:
                    seen.add(cc)
                    nxt.append(cc)
        cur = nxt


# --------------------------------------------------------------------------
# displacements modulo the point group
# --------------------------------------------------------------------------

def _disp_orbit(lat, d):
    """(representative, size) of the point-group orbit of the displacement `d`.

    Cached on the lattice.  Both figures are pure functions of `d` over a
    domain no wider than the cluster diameter, while the geometry build asks
    for them once per *ordered site pair* -- hundreds of thousands of calls
    over a couple of hundred distinct displacements for a run of any size --
    so recomputing the orbit each time dominates the pair table.
    """
    got = lat._disp_orbits.get(d)
    if got is None:
        img = {_apply(m, d) for m in lat.pointgroup}
        got = lat._disp_orbits[d] = (min(img), len(img))
    return got


def canon_disp(lat, d):
    """Representative of the point-group orbit of the displacement `d`."""
    return _disp_orbit(lat, d)[0]


def disp_orbit_size(lat, d):
    """Number of distinct displacements in the point-group orbit of `d`."""
    return _disp_orbit(lat, d)[1]


def apply_point_op(m, s):
    """Act with the point-group element `m` on the integer coordinates `s`."""
    return _apply(m, s)
