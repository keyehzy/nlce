"""The physics: Kitaev's fourth order, and the things that would fake it.

The headline is one rational number, so most of these tests are about the ways
that number could come out right for the wrong reasons -- a manifold that is
not the degenerate one, a parity sector that is not exact, an engine that has
mis-summed the recursion, a decomposition that has mislabelled the operator.
Each is checked against something that does not share the machinery it tests.
"""

from fractions import Fraction as F

import pytest
import reference_series

from nlce_kitaev import effective as eff
from nlce_kitaev import exact, flux, model, pauli
from nlce_kitaev.lattice import PATCHES
from nlce_kitaev.report import JZ_SCAN

#: the patches cheap enough for every test; `row` is 14 sites and gets the
#: ones that say something the smaller patches cannot
FAST = ["plaquette", "stack"]


def _terms(name, order=4, **kw):
    return PATCHES[name], eff.decomposition(PATCHES[name], order=order, **kw)


# --------------------------------------------------------------------------
# the engine, on a model it has not been run on before
# --------------------------------------------------------------------------

def test_the_kernel_matches_the_rational_reference():
    """Spins in a Z_2 sector with a 16-state model space, against the same
    recursion done in exact rationals with no modular arithmetic."""
    problem = model.problem(PATCHES["plaquette"])
    assert problem.solve(4, maxdeg=4) == reference_series.solve(
        problem, 4, maxdeg=4)


def test_the_model_space_is_exactly_the_degenerate_manifold():
    """If any state outside it shared E_D the resolvent would divide by zero,
    and if any state inside it did not, the manifold would be the wrong one."""
    patch = PATCHES["plaquette"]
    problem = model.problem(patch, parity=False)
    inside = {tuple(st) for st, _ in problem.model_space}
    assert len(inside) == 2 ** patch.n_spins
    for m in range(2 ** patch.L):
        state = tuple(m >> s & 1 for s in range(patch.L))
        energy = reference_series.diagonal(problem, state)
        assert (energy == problem.ed) == (state in inside)
        assert energy >= problem.ed


@pytest.mark.parametrize("name", FAST)
def test_the_parity_sector_is_exact(name):
    """H flips spins in pairs, so cutting to one down-spin parity may not
    change a single coefficient."""
    patch = PATCHES[name]
    assert (model.blocks(patch, 4, parity=True)
            == model.blocks(patch, 4, parity=False))


# --------------------------------------------------------------------------
# Kitaev's result
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(PATCHES))
def test_fourth_order_is_minus_one_sixteenth_of_each_plaquette(name):
    patch, terms = _terms(name)
    block = eff.as_flux_operator(patch, terms[(2, 2)])
    assert {faces: coef for faces, coef in block.items() if faces} == {
        (face,): (F(-1, 16), F(0)) for face in patch.faces}


@pytest.mark.parametrize("name", FAST)
def test_odd_orders_vanish(name):
    _, terms = _terms(name)
    for key, block in terms.items():
        if sum(key) % 2:
            assert block == {}, key


@pytest.mark.parametrize("name", FAST)
def test_second_order_is_only_a_constant(name):
    patch, terms = _terms(name)
    for key in ((2, 0), (1, 1), (0, 2)):
        assert set(terms[key]) <= {pauli.identity(patch.n_spins)}, key


@pytest.mark.parametrize("name", FAST)
def test_the_first_state_dependent_operator_is_at_fourth_order(name):
    patch, terms = _terms(name)
    identity = pauli.identity(patch.n_spins)
    for key in eff.keys_by_order(terms):
        if sum(key) < 4:
            assert set(terms[key]) <= {identity}, key
    assert set(terms[(2, 2)]) - {identity}


@pytest.mark.parametrize("jz", JZ_SCAN)
def test_the_coefficient_carries_the_cube_of_the_magnitude_of_jz(jz):
    """Kitaev writes |J_z|^3: the sign of J_z chooses whether a locked dimer
    is aligned or anti-aligned, and reaches the answer no other way."""
    patch, terms = _terms("plaquette", jz=jz)
    got = eff.plaquette_coefficient(patch, terms, patch.faces[0], jz=jz)
    assert got == (eff.kitaev_fourth_order(jz), F(0))


# --------------------------------------------------------------------------
# the operator content: fluxes and nothing else
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(PATCHES))
def test_the_flux_commutes_with_the_hamiltonian_exactly(name):
    patch = PATCHES[name]
    for face in patch.faces:
        assert flux.commutes_with_hamiltonian(patch, patch.flux(face)) \
            == (True, None)


@pytest.mark.parametrize("name", sorted(PATCHES))
def test_perturbation_theory_finds_the_projected_flux(name):
    """The fourth-order operator and the projection of Kitaev's conserved W_p
    are the same Pauli string, reached without sharing a line of code."""
    patch, terms = _terms(name)
    projections = flux.plaquettes(patch)
    found = set(terms[(2, 2)]) - {pauli.identity(patch.n_spins)}
    assert found == set(projections.values())


@pytest.mark.parametrize("name", FAST)
def test_nothing_outside_the_algebra_the_fluxes_generate(name):
    patch, terms = _terms(name, order=6)
    assert eff.outside_flux_algebra(patch, terms) == []


@pytest.mark.parametrize("name", FAST)
def test_the_effective_hamiltonian_commutes_with_every_flux(name):
    patch, terms = _terms(name, order=6)
    for face, q in flux.plaquettes(patch).items():
        for key, block in terms.items():
            for string in block:
                assert pauli.commute(string, q), (key, string, face)


@pytest.mark.parametrize("name", sorted(PATCHES))
def test_the_plaquettes_commute_and_square_to_the_identity(name):
    """The toric code's defining property, and the reason overlapping faces
    are not a problem: two faces share either one effective spin, where they
    carry the same Pauli, or two, where they anticommute on both."""
    patch = PATCHES[name]
    qs = list(flux.plaquettes(patch).values())
    for a, q in enumerate(qs):
        assert pauli.multiply(q, q) == (0, pauli.identity(patch.n_spins))
        for r in qs[a + 1:]:
            assert pauli.commute(q, r)


# --------------------------------------------------------------------------
# against the model itself
# --------------------------------------------------------------------------

@pytest.mark.parametrize("order,ratio", [(2, 16), (4, 64)])
def test_the_series_reproduces_the_spectrum_of_the_patch(order, ratio):
    """Truncated at order n, the deviation from dense diagonalisation falls
    by 2^(n+2) per halving of lambda -- n+2 because the odd orders vanish."""
    patch = PATCHES["plaquette"]
    blocks = model.blocks(patch, order)
    rows = exact.convergence(patch, blocks, [0.1, 0.05, 0.025], order=order)
    assert rows[0][3] < 1e-3
    for row in rows[1:]:
        assert ratio * 0.9 < row[4] < ratio * 1.1


def test_the_flux_gap_is_the_predicted_splitting():
    """Q_p = -1 costs 2 * J_x^2 J_y^2 / 16, which is the vison gap and the
    only thing the fourth-order term does to the spectrum."""
    patch = PATCHES["plaquette"]
    lam = 0.05
    levels = exact.levels(patch, lam, lam)
    gap = levels[8] - levels[7]
    assert abs(gap - 2 * lam ** 4 / 16) < 1e-8
    assert levels[7] - levels[0] < 1e-12


@pytest.mark.slow
def test_the_series_reproduces_the_spectrum_of_the_two_face_patch():
    patch = PATCHES["stack"]
    blocks = model.blocks(patch, 4)
    rows = exact.convergence(patch, blocks, [0.1, 0.05, 0.025], order=4)
    for row in rows[1:]:
        assert 58 < row[4] < 70


def test_dense_diagonalisation_refuses_what_it_cannot_hold():
    with pytest.raises(ValueError, match="caps it at"):
        exact.dense_hamiltonian(PATCHES["row"], 0.1, 0.1)
