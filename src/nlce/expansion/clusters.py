"""The bond/site axis of the expansion, as two objects instead of two trees.

Every observable can be expanded over *bond* clusters or over *site* clusters.
The two differ in exactly three ways -- what the enumeration yields, what
counts as a subcluster, and how far the result is trustworthy -- and in nothing
else, so they are two instances of `ClusterKind` rather than two copies of the
pipeline.

BOND clusters are frozensets of bonds.  They are the classical linked-cluster
choice and are correct at V = 0, but they degrade once V != 0: V is a bond term
of H0, a cluster carries it only on its own bonds, and a sub-bond-set need not
contain every lattice bond between its own sites (the 2-bond path 0-1-2 inside
a triangle is missing the bond (0,2)).  A process leaving sites 0 and 2 both
off-unity then has different energies in cluster and subcluster, the
subtraction fails to cancel, and the weights stop vanishing at the assumed
order -- measurably so from x^5 at order 8.

SITE clusters are connected site sets carrying *every* induced lattice bond, so
a subset of the sites carries exactly the induced bonds of that subset.  A
process confined to a subcluster leaves every other site at n=1, where
(n_i-1)(n_j-1) kills each bond crossing the boundary, so its energy is
identical in cluster and subcluster and cancels in the cumulant.  The expansion
is then exact to its nominal order at every V/U.
"""

from itertools import combinations

from nlce.core.lattice import (connected, induced_bonds, iter_clusters,
                               iter_site_clusters, orbit_size, site_orbit_size,
                               sites_of, unpack, unpack_sites)


class ClusterKind:
    """How clusters are enumerated, subdivided and named.

    name        short identifier used in cache filenames and CLI flags
    size_word   what the size parameter counts, for messages ("order"/"sites")
    size_tag    filename fragment for a size, e.g. "o8" or "s10"
    """

    def __init__(self, name, size_word, size_letter):
        self.name = name
        self.size_word = size_word
        self._letter = size_letter

    def size_tag(self, size):
        return "%s%d" % (self._letter, size)

    def stream(self, lat, size):
        """Yield (level, [(sites, bonds, orbit_size), ...]) for each level.

        Streamed one level at a time: the enumeration is the memory bottleneck
        of the whole calculation, and only two consecutive levels are ever
        resident.  Callers must consume each level before asking for the next.
        """
        raise NotImplementedError

    def subclusters(self, nv, edges):
        """Yield (verts, sub_edges, sub_idx) per proper connected subcluster.

        Vertices are the integers 0..nv-1 of a canonical graph, so this is the
        subtraction's view of a cluster, not the lattice's.  `sub_idx` gives the
        positions of `sub_edges` within `edges`, which the chiral channel needs
        to carry the current pattern down to the subcluster.
        """
        raise NotImplementedError


class _BondClusters(ClusterKind):

    def stream(self, lat, size):
        for n, packed in iter_clusters(lat, size):
            level = []
            for pc in packed:
                bl = unpack(pc)
                level.append((sorted(sites_of(bl)), bl, orbit_size(lat, bl)))
            yield n, level

    def subclusters(self, nv, edges):
        n = len(edges)
        for k in range(1, n):
            for comb in combinations(range(n), k):
                sub = [edges[i] for i in comb]
                if connected(sub):
                    yield sorted(sites_of(sub)), sub, comb


class _SiteClusters(ClusterKind):

    def stream(self, lat, size):
        for s, packed in iter_site_clusters(lat, size):
            level = []
            for pc in packed:
                sts = sorted(unpack_sites(pc))
                level.append((sts, induced_bonds(lat, sts),
                              site_orbit_size(lat, sts)))
            yield s, level

    def subclusters(self, nv, edges):
        """Induced sub-site-sets.

        Cheaper than the bond analogue -- 2^nv masks rather than 2^nbonds, and
        an induced cluster has many more bonds than sites.
        """
        for mask in range(1, (1 << nv) - 1):
            verts = [i for i in range(nv) if mask >> i & 1]
            vs = set(verts)
            idx = [i for i, (u, w) in enumerate(edges) if u in vs and w in vs]
            sub = [edges[i] for i in idx]
            if _verts_connected(verts, sub):
                yield verts, sub, idx


def _verts_connected(verts, edges):
    if len(verts) <= 1:
        return True
    adj = {v: [] for v in verts}
    for u, w in edges:
        adj[u].append(w)
        adj[w].append(u)
    seen = {verts[0]}
    stack = [verts[0]]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen) == len(verts)


BOND = _BondClusters("bond", "order", "o")
SITE = _SiteClusters("site", "sites", "s")

KINDS = {"bond": BOND, "site": SITE}
