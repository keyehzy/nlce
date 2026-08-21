"""Cluster enumeration, canonical forms and the packed encoding.

The packed encoding must reproduce the frozenset enumeration exactly -- same
canonical representatives, same classes, same multiplicities -- because the
whole series depends on the class counts being right.
"""

import pytest

from nlce.core.lattice import (CHAIN, SQUARE, TRIANGULAR, canon, canon_packed,
                               canon_disp, connected, disp_orbit_size,
                               enumerate_clusters, induced_bonds,
                               iter_clusters, iter_site_clusters, orbit_size,
                               pack, sites_of, unpack, unpack_sites)

LATTICES = [TRIANGULAR, SQUARE, CHAIN]


@pytest.mark.parametrize("lat", LATTICES, ids=lambda l: l.name)
def test_pack_roundtrip_and_canonical_agreement(lat):
    for _, packed in iter_clusters(lat, 5):
        for pc in packed:
            bl = unpack(pc)
            assert pack(bl) == pc
            fs, _ = canon(lat, bl)
            # the packed representative is the same choice as canon()
            assert frozenset(bl) == fs
            assert canon_packed(lat, bl) == pc


def test_triangular_cluster_counts():
    """Bond-cluster class counts, a fixed property of the lattice."""
    counts = [len(p) for _, p in iter_clusters(TRIANGULAR, 6)]
    assert counts == [1, 3, 12, 60, 375, 2613]


@pytest.mark.slow
def test_triangular_cluster_counts_to_order_8():
    """The same, out to the order the production runs use."""
    counts = [len(p) for _, p in iter_clusters(TRIANGULAR, 8)]
    assert counts == [1, 3, 12, 60, 375, 2613, 19074, 143660]


def test_triangular_site_cluster_counts():
    counts = [len(p) for _, p in iter_site_clusters(TRIANGULAR, 7)]
    assert counts == [1, 1, 3, 7, 22, 82, 333]


def test_enumerate_clusters_wrapper():
    reps = enumerate_clusters(TRIANGULAR, 5)
    assert [len(r) for r in reps[1:]] == [1, 3, 12, 60, 375]
    assert all(isinstance(c, frozenset) for c in reps[5])


def test_packed_encoding_rejects_oversized_runs():
    """Coordinates are one signed byte; the guard must fire, not overflow."""
    with pytest.raises(ValueError):
        next(iter_clusters(TRIANGULAR, 101))


@pytest.mark.parametrize("lat", LATTICES, ids=lambda l: l.name)
def test_point_group_is_closed(lat):
    def mul(p, q):
        return (p[0] * q[0] + p[1] * q[2], p[0] * q[1] + p[1] * q[3],
                p[2] * q[0] + p[3] * q[2], p[2] * q[1] + p[3] * q[3])
    G = set(lat.pointgroup)
    assert (1, 0, 0, 1) in G
    for g in G:
        for h in G:
            assert mul(g, h) in G


def test_triangular_point_group_is_d6():
    assert len(TRIANGULAR.pointgroup) == 12
    assert len(SQUARE.pointgroup) == 8


def test_orbit_size_divides_group_order():
    for _, packed in iter_clusters(TRIANGULAR, 4):
        for pc in packed:
            assert 12 % orbit_size(TRIANGULAR, unpack(pc)) == 0


def test_disp_orbit_of_origin_is_trivial():
    assert disp_orbit_size(TRIANGULAR, (0, 0)) == 1
    assert canon_disp(TRIANGULAR, (0, 0)) == (0, 0)


def test_site_clusters_carry_every_induced_bond():
    """The property the whole site expansion rests on."""
    for _, packed in iter_site_clusters(TRIANGULAR, 5):
        for pc in packed:
            sts = sorted(unpack_sites(pc))
            bl = induced_bonds(TRIANGULAR, sts)
            assert connected(bl) or len(sts) == 1
            # a triangle of sites must carry all three bonds, not two
            for i, u in enumerate(sts):
                for w in sts[i + 1:]:
                    d = (w[0] - u[0], w[1] - u[1])
                    neighbours = TRIANGULAR.dirs + [(-a, -b)
                                                    for a, b in TRIANGULAR.dirs]
                    if d in neighbours:
                        assert (u, w) in bl or (w, u) in bl


def test_connected_rejects_disjoint_bonds():
    assert connected([((0, 0), (1, 0)), ((1, 0), (2, 0))])
    assert not connected([((0, 0), (1, 0)), ((5, 0), (6, 0))])


def test_sites_of_collects_endpoints():
    assert sites_of([((0, 0), (1, 0)), ((1, 0), (1, 1))]) == {
        (0, 0), (1, 0), (1, 1)}


# ------------------------------------------------- canonical-labelling memo ----

def test_canonical_memo_is_stable_and_read_only():
    """A cached perm is shared, so a caller must not be able to mutate it."""
    from nlce.core.graphs import canonical
    edges = [(0, 1), (1, 2), (2, 0), (2, 3)]
    a = canonical(4, edges)
    b = canonical(4, list(reversed([(v, u) for u, v in edges])))
    assert a == b                       # same graph, whatever the edge order
    assert isinstance(a[1], tuple)      # immutable, so no aliasing bug


def test_canonical_memo_survives_being_dropped():
    """The cap clears the memo; results must not depend on that."""
    from nlce.core import graphs
    edges = [(0, 1), (1, 2), (2, 3)]
    want = graphs.canonical(4, edges)
    graphs._CANON_CACHE.clear()
    assert graphs.canonical(4, edges) == want
