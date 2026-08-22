"""The compiled engine against the rational reference, on models it has not seen.

The engine knows no physics, so it is tested with plenty of it: soft-core
bosons, spins with a conserved magnetization, spinless fermions whose terms
carry Jordan-Wigner masks, spinful fermions at fixed (N_up, N_down), bosons at
fixed particle number and dipole moment, and a pairing model held in a fermion
parity sector.  All of them go through `reference_series`, which runs the same
recursion in exact rationals.

The failure mode being guarded is not a crash.  A lost prime, a reconstruction
accepted before it converged, or a state-space ranking that is not injective
all return a plausible series that is simply wrong.
"""

import math
from fractions import Fraction as F

import pytest
import reference_series
import test_operators as ops

from nlce.core import kernel
from nlce.core.kernel import MAX_CHARGES, Charge, Space


def chain(n):
    return n + 1, [(i, i + 1) for i in range(n)]


def ring(n):
    return n, [(i, (i + 1) % n) for i in range(n)]


# --------------------------------------------------------------------------
# three models, as data
# --------------------------------------------------------------------------

def field(space):
    """A site-dependent potential, to keep the reference non-degenerate.

    Place values in base d, so that the total is the mixed-radix encoding of the
    state and no two states share it.  Carried at coupling 1 against an
    interaction whose coupling has a large denominator, this makes the
    unperturbed spectrum non-degenerate by construction: the field contributes a
    distinct integer per state and the interaction can never move it by one.
    A degeneracy is a legitimate error, not a test case.
    """
    return [kernel.Term.from_map(
        space, (i,), {(n,): ((n,), n * space.d ** i) for n in range(space.d)})
        for i in range(space.L)]


def density_density(space, bonds):
    d = space.d
    return [kernel.Term.from_map(
        space, (i, j), {(a, b): ((a, b), a * b) for a in range(d) for b in range(d)})
        for i, j in bonds]


def boson_hop(space, bonds):
    d = space.d
    out = []
    for i, j in bonds:
        out.append(kernel.Term.from_map(
            space, (i, j), {(a, c): ((a + 1, c - 1), c)
                            for a in range(d - 1) for c in range(1, d)}))
        out.append(kernel.Term.from_map(
            space, (i, j), {(a, c): ((a - 1, c + 1), a)
                            for a in range(1, d) for c in range(d - 1)}))
    return out


def spin_flip(space, bonds):
    """S+_i S-_j + S-_i S+_j: the same tables fermions use, with no masks."""
    out = []
    for i, j in bonds:
        out.append(kernel.Term.from_map(space, (i, j), {(0, 1): ((1, 0), 1)}))
        out.append(kernel.Term.from_map(space, (i, j), {(1, 0): ((0, 1), 1)}))
    return out


def fermion_hop(space, bonds):
    """c+_i c_j + c+_j c_i, each with its Jordan-Wigner string."""
    out = []
    for i, j in bonds:
        for a, b in ((i, j), (j, i)):
            mask = kernel.jw_mask(space, (a, b), (("cd", a), ("c", b)))
            cfg = (0, 1) if a < b else (1, 0)
            dest = (1, 0) if a < b else (0, 1)
            sup = (a, b) if a < b else (b, a)
            out.append(kernel.Term.from_map(
                space, sup, {cfg: (dest, 1)}, mask=mask))
    return out


def make_problem(kind, L, bonds, n, couplings, ref=None, extra_pert=(),
                 model_space=None):
    d = 3 if kind == "boson" else 2
    sp = kernel.Space(L, d, n=n)
    hop = {"boson": boson_hop, "spin": spin_flip, "fermion": fermion_hop}[kind]
    pert = [hop(sp, bonds)] + [op(sp, bonds) for op in extra_pert]
    diag = [(F(couplings[0]), density_density(sp, bonds)),
            (F(couplings[1]), field(sp))]
    if model_space is None:
        model_space = [(ref, 1)]
    pr = kernel.Problem(sp, pert, diagonal=diag, ed=0, model_space=model_space)
    # RS measures denominators from the reference energy
    pr.ed = reference_series.diagonal(pr, tuple(model_space[0][0]))
    return pr


def neel(L):
    return tuple(k % 2 for k in range(L))


CASES = [
    ("boson", 4, [(i, i + 1) for i in range(3)], 4, (F(1, 97), F(1)), (1,) * 4),
    ("boson", 5, [(i, (i + 1) % 5) for i in range(5)], 5, (F(0), F(1)), (1,) * 5),
    ("spin", 6, [(i, i + 1) for i in range(5)], 3, (F(2, 101), F(1)), neel(6)),
    ("spin", 6, [(i, (i + 1) % 6) for i in range(6)], 3, (F(-3, 89), F(1)), neel(6)),
    ("fermion", 6, [(i, i + 1) for i in range(5)], 3, (F(2, 101), F(1)), neel(6)),
    ("fermion", 6, [(i, (i + 1) % 6) for i in range(6)], 3, (F(-3, 89), F(1)), neel(6)),
]


@pytest.mark.parametrize("kind,L,bonds,n,coup,ref", CASES)
def test_energy_series_matches_the_reference(kind, L, bonds, n, coup, ref):
    pr = make_problem(kind, L, bonds, n, coup, ref=ref)
    got = pr.solve(6)
    want = reference_series.solve(pr, 6)
    assert {k: v for k, v in got.items()} == want


@pytest.mark.parametrize("kind", ["spin", "fermion"])
def test_degenerate_model_space(kind):
    """m > 1: a Bloch effective Hamiltonian rather than a single energy."""
    # every adjacent pair on a chain: they are degenerate under a bond
    # interaction, and the manifold has to be complete or states outside it
    # share its energy and the resolvent divides by zero
    L, bonds = 6, [(i, i + 1) for i in range(5)]
    states = [tuple(1 if k in (j, j + 1) else 0 for k in range(L))
              for j in range(L - 1)]
    sp = kernel.Space(L, 2, n=2)
    hop = {"spin": spin_flip, "fermion": fermion_hop}[kind]
    pr = kernel.Problem(sp, [hop(sp, bonds)],
                        diagonal=[(F(1, 3), density_density(sp, bonds))], ed=0,
                        model_space=[(s, 1) for s in states])
    pr.ed = reference_series.diagonal(pr, states[0])
    assert reference_series.diagonal(pr, states[1]) == pr.ed
    assert pr.solve(4) == reference_series.solve(pr, 4)


def test_multi_parameter_series():
    """K = 2: the g^1 and g^2 coefficients of a second perturbation."""
    L, bonds = 5, [(i, (i + 1) % 5) for i in range(5)]
    pr = make_problem("boson", L, bonds, L, (F(1, 97), F(1)),
                      ref=(1,) * L, extra_pert=[spin_flip])
    assert pr.solve(4, maxdeg=2) == reference_series.solve(pr, 4, maxdeg=2)


def test_fermions_and_spins_differ_only_by_the_mask():
    """Same tables; on a ring the strings are what makes them different models.

    On an open chain every string is empty and the two series coincide.  Closing
    the ring gives the wrap bond a string, and two things follow that are
    physics rather than accidents, so both are pinned here.

    The difference first appears at order L.  A closed path crosses the wrap
    bond an even number of times unless it winds, and the string cancels in
    pairs, so nothing below the circumference can see it.

    And it appears only at even filling: the wrap term picks up (-1)^(N-1),
    which is the Jordan-Wigner boundary condition.  At odd N the two models
    agree exactly however far the series is carried.
    """
    L = 6
    open_chain = [(i, i + 1) for i in range(L - 1)]
    closed = open_chain + [(0, L - 1)]
    coup = (F(2, 101), F(1))

    ref = neel(L)
    a = make_problem("spin", L, open_chain, 3, coup, ref=ref).solve(4)
    b = make_problem("fermion", L, open_chain, 3, coup, ref=ref).solve(4)
    assert a == b

    even = (1, 0, 1, 0, 0, 0)
    a = make_problem("spin", L, closed, 2, coup, ref=even).solve(L)
    b = make_problem("fermion", L, closed, 2, coup, ref=even).solve(L)
    assert a != b
    assert [k for k in a if a[k] != b[k]] == [(L,)]

    a = make_problem("spin", L, closed, 3, coup, ref=ref).solve(L)
    b = make_problem("fermion", L, closed, 3, coup, ref=ref).solve(L)
    assert a == b


# --------------------------------------------------------------------------
# the modular machinery
# --------------------------------------------------------------------------

def small_problem():
    L, bonds = 5, [(i, (i + 1) % 5) for i in range(5)]
    return make_problem("boson", L, bonds, L, (F(1, 97), F(1)), ref=(1,) * L)


def test_matrix_free_agrees_with_csr():
    pr = small_problem()
    assert pr.solve(5, mode="csr") == pr.solve(5, mode="matrix-free")


def test_auto_mode_regenerates_hops_under_a_tight_budget():
    rep = {}
    small_problem().solve(4, csr_budget_gb=0.0, report=rep)
    assert rep["hops"] == "matrix-free"


def test_bad_primes_are_rejected_not_reported():
    """Small primes make the rejection path fire; 61-bit primes never do."""
    pr = small_problem()
    rep = {}
    got = pr.solve(4, prime_bits=5, max_primes=4000, report=rep)
    assert rep["bad_primes"] > 0
    assert got == reference_series.solve(pr, 4)


def test_unconverged_reconstruction_is_an_error_not_a_guess():
    with pytest.raises(RuntimeError):
        small_problem().solve(6, max_primes=2)


def test_degenerate_denominator_raises():
    """A denominator that vanishes over Q is physics, not a bad prime."""
    L, bonds = 4, [(i, i + 1) for i in range(3)]
    sp = kernel.Space(L, 2, n=2)
    pr = kernel.Problem(sp, [spin_flip(sp, bonds)],
                        diagonal=[(F(1), density_density(sp, bonds))], ed=0,
                        model_space=[((1, 0, 1, 0), 1)])
    with pytest.raises(ZeroDivisionError):
        pr.solve(3)


# --------------------------------------------------------------------------
# input validation
# --------------------------------------------------------------------------

def test_state_space_too_large_is_refused():
    sp = kernel.Space(40, 16, n=40)
    pr = kernel.Problem(sp, [[kernel.Term.from_map(sp, (0,), {})]],
                        model_space=[((0,) * 40, 1)])
    with pytest.raises(ValueError):
        pr.solve(1)


def test_model_state_must_respect_the_conserved_total():
    sp = kernel.Space(4, 2, n=2)
    pr = kernel.Problem(sp, [spin_flip(sp, [(0, 1)])],
                        model_space=[((1, 1, 1, 0), 1)])
    with pytest.raises(ValueError):
        pr.solve(1)


def test_support_out_of_range_is_refused():
    sp = kernel.Space(4, 2, n=2)
    with pytest.raises(ValueError):
        kernel.Problem(sp, [[kernel.Term.from_map(sp, (0, 9), {})]],
                       model_space=[((1, 1, 0, 0), 1)]).solve(1)


# --------------------------------------------------------------------------
# expectation values
# --------------------------------------------------------------------------

def pair_op(space, u, w, kind):
    hop = {"boson": boson_hop, "spin": spin_flip, "fermion": fermion_hop}[kind]
    return hop(space, [(min(u, w), max(u, w))])


@pytest.mark.parametrize("kind,L,bonds,n,coup,ref", CASES)
def test_expectations_match_the_reference(kind, L, bonds, n, coup, ref):
    """Every site pair at once, contracted against one pair of series."""
    pr = make_problem(kind, L, bonds, n, coup, ref=ref)
    obs = [pair_op(pr.space, u, w, kind)
           for u in range(L) for w in range(u + 1, L)]
    order = 4
    energy, values = pr.expectations(order, obs)
    want_e, want_v = reference_series.expectations(pr, order, obs)
    assert energy == want_e
    assert values == want_v


def test_chained_observable_matches_the_reference():
    """A product of operators, applied through an intermediate vector."""
    pr = small_problem()
    op = boson_hop(pr.space, [(0, 1), (2, 3)])
    obs = [[kernel.scale(op, -1), op]]
    got = pr.expectations(4, obs)[1]
    assert got == reference_series.expectations(pr, 4, obs)[1]


def test_expectation_agrees_with_the_multi_parameter_route():
    """dE/dg two ways: the K = 2 recursion and the contraction."""
    L, bonds = 5, [(i, (i + 1) % 5) for i in range(5)]
    coup, ref = (F(1, 97), F(1)), (1,) * L
    a = make_problem("boson", L, bonds, L, coup, ref=ref,
                     extra_pert=[spin_flip])
    from_series = a.solve(4, maxdeg=1)
    b = make_problem("boson", L, bonds, L, coup, ref=ref)
    from_contraction = b.expectations(4, [spin_flip(b.space, bonds)])[1][0]
    assert [from_series[(n, 1)][0][0] for n in range(5)] == from_contraction


def test_transposing_a_fermion_term_keeps_its_mask():
    """The string depends on the sites, not on the direction of the hop."""
    sp = kernel.Space(6, 2, n=3)
    for t in fermion_hop(sp, [(1, 4)]):
        assert t.transpose().mask == t.mask


def test_a_non_injective_term_is_not_transposable():
    sp = kernel.Space(3, 2, n=1)
    bad = kernel.Term.from_map(sp, (0, 1), {(1, 0): ((0, 1), 1),
                                            (0, 1): ((0, 1), 1)})
    with pytest.raises(ValueError):
        bad.transpose()


def test_a_term_that_breaks_the_conservation_law_is_refused():
    """Its destination would be ranked against the wrong table, silently."""
    sp = kernel.Space(4, 3, n=2)
    bad = kernel.Term.from_map(sp, (0,), {(1,): ((2,), 1)})
    with pytest.raises(ValueError):
        kernel.Problem(sp, [[bad]], model_space=[((1, 1, 0, 0), 1)]).solve(1)


def test_expectations_agree_between_csr_and_matrix_free():
    pr = small_problem()
    obs = [pair_op(pr.space, 0, 1, "boson")]
    assert (pr.expectations(4, obs, mode="csr")
            == pr.expectations(4, obs, mode="matrix-free"))


# --------------------------------------------------------------------------
# conserved charges
# --------------------------------------------------------------------------
#
# The sector is cut out by any number of additive charges, each an integer
# table over the sites and the local states.  What that buys, beyond a second
# particle number, is that the ranking stays dense on the smaller sector: the
# tests below pin the sector sizes as well as the series, because an index that
# is merely injective and one that is exactly right cost different memory and
# are told apart by nothing else.


def nothing(space):
    """A term that annihilates every state; valid under any charge."""
    return kernel.Term.from_map(space, (0,), {})


NEEL = [(1, 0), (0, 1), (1, 0), (0, 1)]


def hubbard(L, bonds, nup, ndn, modes, local=ops.SPINFUL, graded=True,
            u=F(1, 97)):
    """Spinful fermions on d = 4 physical sites, at fixed (N_up, N_down).

    The sector is C(L, N_up) * C(L, N_down) rather than the C(2L, N) an
    expansion into 2L unrelated orbitals would rank, and the support of a
    hopping term is two sites rather than four.

    Everything is written in the mode occupations -- the reference state, the
    interaction, the potential -- so that only the encoding changes when
    `local` does, and the series may not.
    """
    d = len(local)
    index = {m: n for n, m in enumerate(local)}
    parity = [(a + b) % 2 for a, b in local]
    sp = Space(L, d,
               charges=[Charge("N_up", nup, [a for a, _ in local]),
                        Charge("N_down", ndn, [b for _, b in local])],
               parity=parity if graded else None)
    hop = [ops.packed_hop(sp, local, a, b, spin)
           for i, j in bonds for a, b in ((i, j), (j, i)) for spin in (0, 1)]
    double = index[(1, 1)]
    doubles = [kernel.Term.from_map(sp, (i,), {(double,): ((double,), 1)})
               for i in range(L)]
    # a potential distinct on every state, so that the reference stays
    # non-degenerate; base 6 because the local value runs 0..3
    pot = [kernel.Term.from_map(
        sp, (i,), {(n,): ((n,), (a + 2 * b) * 6 ** i)
                   for n, (a, b) in enumerate(local)})
        for i in range(L)]
    ref = tuple(index[m] for m in modes)
    pr = kernel.Problem(sp, [hop], diagonal=[(u, doubles), (F(1), pot)], ed=0,
                        model_space=[(ref, 1)])
    pr.ed = reference_series.diagonal(pr, ref)
    return pr


def test_hubbard_series_matches_the_reference():
    L = 4
    pr = hubbard(L, [(i, i + 1) for i in range(L - 1)], 2, 2, NEEL)
    assert pr.solve(4) == reference_series.solve(pr, 4)


def test_the_hubbard_sector_is_indexed_exactly():
    """Hopping is ergodic on the sector, so BFS must find it whole and no larger."""
    L = 4
    pr = hubbard(L, [(i, (i + 1) % L) for i in range(L)], 2, 2, NEEL)
    rep = {}
    pr.solve(6, report=rep)
    assert rep["states"] == math.comb(L, 2) ** 2 == 36


def test_reordering_the_local_basis_leaves_the_series_alone():
    """Which digit names which local state is a labelling, and nothing else.

    |0>, |up>, |up down>, |down> is graded by the digit and |0>, |up>, |down>,
    |up down> is not, so the two agree only if the string reads the parity
    table rather than the digit.  The charge tables move with the ordering too.
    """
    L = 4
    bonds = [(i, (i + 1) % L) for i in range(L)]
    a = hubbard(L, bonds, 2, 2, NEEL)
    b = hubbard(L, bonds, 2, 2, NEEL, local=ops.SPINFUL_ALT)
    assert a.space.d == b.space.d and a.space.charges[0].values != \
        b.space.charges[0].values
    assert a.solve(4) == b.solve(4)


def test_dropping_the_grading_changes_the_model():
    """The negative control: the reordering only survives because of the table."""
    L = 4
    bonds = [(i, (i + 1) % L) for i in range(L)]
    a = hubbard(L, bonds, 2, 2, NEEL, local=ops.SPINFUL_ALT)
    b = hubbard(L, bonds, 2, 2, NEEL, local=ops.SPINFUL_ALT, graded=False)
    assert a.solve(4) != b.solve(4)
    assert a.solve(4) == reference_series.solve(a, 4)


def test_the_two_hubbard_charges_are_both_enforced():
    """A term that trades an up for a down conserves N but neither charge."""
    sp = Space(4, 4, charges=[Charge("N_up", 2, [0, 1, 1, 0]),
                              Charge("N_down", 2, [0, 0, 1, 1])])
    flip = kernel.Term.from_map(sp, (0,), {(1,): ((3,), 1)})
    with pytest.raises(ValueError, match="N_up"):
        kernel.Problem(sp, [[flip]], model_space=[((1, 1, 3, 3), 1)]).solve(1)


def test_a_model_state_must_carry_every_charge():
    """N_up is right here, so the message has to name the one that is not."""
    sp = Space(4, 4, charges=[Charge("N_up", 2, [0, 1, 1, 0]),
                              Charge("N_down", 2, [0, 0, 1, 1])])
    with pytest.raises(ValueError, match="N_down"):
        kernel.Problem(sp, [[nothing(sp)]],
                       model_space=[((1, 1, 3, 0), 1)]).solve(1)


# --- site-dependent charges ------------------------------------------------

def pair_hop(space, j):
    """b+_{j-1} b+_{j+1} b_j b_j: one boson each way, so the dipole moment holds."""
    d = space.d
    rule = {(a, c, e): ((a + 1, c - 2, e + 1), c * (c - 1))
            for a in range(d - 1) for c in range(2, d) for e in range(d - 1)}
    return kernel.Term.from_map(space, (j - 1, j, j + 1), rule)


def dipole_space(L=5, nmax=2, n=3, p=6):
    return Space(L, nmax + 1, charges=[
        Charge("N", n, range(nmax + 1)),
        Charge("dipole", p,
               [[i * k for k in range(nmax + 1)] for i in range(L)])])


def test_a_plain_hop_does_not_conserve_a_dipole_moment():
    """It conserves the other charge, so the message has to say which one."""
    sp = dipole_space()
    with pytest.raises(ValueError, match="dipole"):
        kernel.Problem(sp, [boson_hop(sp, [(0, 1)])],
                       model_space=[((0, 1, 1, 1, 0), 1)]).solve(1)


def test_a_dipole_conserving_model_matches_the_reference():
    sp = dipole_space()
    ref = (0, 2, 0, 0, 1)
    pert = [pair_hop(sp, j) for j in range(1, sp.L - 1)]
    pr = kernel.Problem(sp, [pert], diagonal=[(F(1), field(sp))], ed=0,
                        model_space=[(ref, 1)])
    pr.ed = reference_series.diagonal(pr, ref)
    assert pr.solve(4) == reference_series.solve(pr, 4)


# --- modular charges -------------------------------------------------------

def test_a_modular_charge_holds_a_pairing_model_in_one_sector():
    """Pairing moves N by two, so only the fermion parity is left to fix.

    Without it the alternative is the whole 2^L Fock space; with it the sector
    is half of that, and still exactly ranked.
    """
    L = 6
    sp = Space(L, 2, charges=[Charge("parity", 0, [0, 1], modulus=2)])
    pert = []
    for i, j in [(i, i + 1) for i in range(L - 1)]:
        for o in ((("cd", i), ("c", j)), (("cd", j), ("c", i)),
                  (("cd", i), ("cd", j)), (("c", j), ("c", i))):
            pert.append(ops.build_term(sp, o))
    ref = (0,) * L
    pr = kernel.Problem(sp, [pert], diagonal=[(F(1), field(sp))], ed=0,
                        model_space=[(ref, 1)])
    pr.ed = reference_series.diagonal(pr, ref)
    rep = {}
    got = pr.solve(5, report=rep)
    assert rep["states"] == 2 ** (L - 1)
    assert got == reference_series.solve(pr, 5)


def test_a_state_in_the_wrong_modular_sector_is_refused():
    sp = Space(4, 2, charges=[Charge("parity", 0, [0, 1], modulus=2)])
    with pytest.raises(ValueError, match="modulo 2"):
        kernel.Problem(sp, [[nothing(sp)]],
                       model_space=[((1, 0, 0, 0), 1)]).solve(1)


# --- the indexing strategies -----------------------------------------------

def test_n_is_sugar_for_a_single_charge():
    assert Space(4, 3, n=2)._raw() == Space(
        4, 3, charges=[Charge("N", 2, [0, 1, 2])])._raw()


def test_n_and_charges_are_mutually_exclusive():
    with pytest.raises(ValueError):
        Space(4, 3, n=2, charges=[Charge("N", 2, [0, 1, 2])])


def test_a_scaled_charge_table_indexes_the_same_sector():
    """The same operators through the general ranker instead of the digit-sum one.

    q(n) = 2n cuts out exactly the states q(n) = n does, but is no longer the
    bounded-composition special case, so this compares the two code paths on a
    problem whose answer cannot depend on which one runs.
    """
    L, bonds = 5, [(i, (i + 1) % 5) for i in range(5)]
    a = make_problem("boson", L, bonds, L, (F(1, 97), F(1)), ref=(1,) * L)
    b = kernel.Problem(Space(L, 3, charges=[Charge("N", 2 * L, [0, 2, 4])]),
                       a.perturbations, diagonal=a.diagonal, ed=a.ed,
                       model_space=a.model_space)
    assert a.solve(4) == b.solve(4)


def test_a_charge_outside_its_reachable_range_is_refused():
    sp = Space(4, 2, n=9)
    with pytest.raises(ValueError, match="reachable range"):
        kernel.Problem(sp, [[nothing(sp)]],
                       model_space=[((1, 1, 1, 1), 1)]).solve(1)


def test_an_empty_sector_is_refused():
    """In range, but carried by no state: only the count can tell."""
    sp = Space(4, 2, charges=[Charge("N", 3, [0, 2])])
    with pytest.raises(ValueError, match="sector is empty"):
        kernel.Problem(sp, [[nothing(sp)]],
                       model_space=[((1, 1, 0, 0), 1)]).solve(1)


def test_more_charges_than_the_engine_packs_are_refused():
    with pytest.raises(ValueError):
        Space(4, 2, charges=[Charge("q%d" % k, 0, [0, 1])
                             for k in range(MAX_CHARGES + 1)])


def test_a_ranking_table_too_large_is_refused():
    """A dense index wants a few global charges, not one constraint per site."""
    sp = Space(20, 2, charges=[Charge("q%d" % k, 400, [0, 100])
                               for k in range(4)])
    with pytest.raises(ValueError, match="ranking table"):
        kernel.Problem(sp, [[nothing(sp)]],
                       model_space=[((1,) * 4 + (0,) * 16, 1)]).solve(1)
