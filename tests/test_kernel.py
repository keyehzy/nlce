"""The compiled engine against the rational reference, on three models.

The engine knows no physics, so it is tested with physics it has never seen:
soft-core bosons, spins with a conserved magnetization, and spinless fermions
whose terms carry Jordan-Wigner masks.  All three go through
`reference_series`, which runs the same recursion in exact rationals.

The failure mode being guarded is not a crash.  A lost prime, a reconstruction
accepted before it converged, or a state-space ranking that is not injective
all return a plausible series that is simply wrong.
"""

from fractions import Fraction as F

import pytest
import reference_series

from nlce.core import kernel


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
