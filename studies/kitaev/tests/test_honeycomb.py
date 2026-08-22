"""The brick wall really is a honeycomb, and the patches really are dimerised.

The geometry is the one input to this study that no later check would catch:
a wrong link assignment still gives every site three neighbours, still gives a
degenerate manifold, and still gives a series -- just not the Kitaev model's.
So the two properties that define it are pinned here directly.
"""

import pytest

from nlce_kitaev.lattice import (PATCHES, Patch, face_edges, face_ring,
                                 horizontal_type, z_partner)


@pytest.mark.parametrize("name", sorted(PATCHES))
def test_every_site_has_one_link_of_each_type_it_can_have(name):
    patch = PATCHES[name]
    seen = {i: [] for i in range(patch.L)}
    for typ, bonds in patch.links.items():
        for i, j in bonds:
            seen[i].append(typ)
            seen[j].append(typ)
    for i, types in seen.items():
        assert len(types) == len(set(types)), "site %d repeats a type" % i
        assert "z" in types, "site %d has no z-link" % i


@pytest.mark.parametrize("name", sorted(PATCHES))
def test_dimers_partition_the_patch(name):
    patch = PATCHES[name]
    covered = [s for d in patch.dimers for s in d]
    assert sorted(covered) == list(range(patch.L))
    assert len(patch.links["z"]) == patch.n_spins
    for i, j in patch.dimers:
        assert (i, j) in patch.links["z"] or (j, i) in patch.links["z"]


@pytest.mark.parametrize("face", [(0, 0), (2, 0), (1, 1), (-2, 4)])
def test_face_types_cycle_x_y_z(face):
    """The honeycomb's signature, and the thing a plausible-looking wrong
    assignment gets wrong: consecutive edges of a hexagon run through all
    three axes in order, not z, a, b, z, b, a."""
    types = [t for _, t in face_edges(face)]
    assert types[3:] == types[:3]
    assert set(types[:3]) == {"x", "y", "z"}


@pytest.mark.parametrize("name", sorted(PATCHES))
def test_each_face_has_two_links_of_each_type(name):
    patch = PATCHES[name]
    for face in patch.faces:
        counts = {}
        for _, typ in face_edges(face):
            counts[typ] = counts.get(typ, 0) + 1
        assert counts == {"x": 2, "y": 2, "z": 2}


@pytest.mark.parametrize("name", sorted(PATCHES))
def test_a_face_touches_exactly_four_effective_spins(name):
    """Two dimers lie wholly inside the hexagon and two stick out of it, which
    is what contracts the honeycomb to a square lattice."""
    patch = PATCHES[name]
    for face in patch.faces:
        assert len(patch.face_dimers(face)) == 4
        inside = sum(1 for i, j in patch.dimers
                     if patch.sites[i] in face_ring(face)
                     and patch.sites[j] in face_ring(face))
        assert inside == 2


def test_z_partner_is_an_involution():
    for x in range(-3, 4):
        for y in range(-3, 4):
            assert z_partner(z_partner((x, y))) == (x, y)


def test_horizontal_types_alternate_along_a_row_and_between_rows():
    for x in range(-3, 4):
        assert horizontal_type((x, 0)) != horizontal_type((x + 1, 0))
        assert horizontal_type((x, 0)) != horizontal_type((x, 1))


def test_a_face_corner_must_start_a_vertical_edge():
    with pytest.raises(ValueError, match="x . y even"):
        Patch([(0, 1)])


def test_render_labels_every_dimer():
    text = PATCHES["stack"].render()
    for p in range(PATCHES["stack"].n_spins):
        assert "|%d" % p in text
