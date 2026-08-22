"""The term encoding against explicit anticommutation.

A term is a table over its support times the parity of a fixed mask.  For
fermions that mask is the Jordan-Wigner string, and the claim the whole
representation rests on is that the factorization is *exact*: the sign splits
into a part depending on the support configuration, which the table holds, and
the parity of occupations outside it, which the mask holds.

The reference here is the ordered-product algebra -- a state is the sorted
tuple of occupied sites, c and c-dagger move through it counting transpositions
-- and it knows nothing about masks.  Each term's table is built from
support-only states, its mask from `kernel.jw_mask`, and the pair is then asked
to predict every matrix element over the whole Fock space.
"""

import itertools

import pytest
import reference_series

from nlce.core import kernel

L_SMALL, L_BIG = 4, 6


def apply_ops(ops, occ):
    """ops applied right to left; occ is the sorted tuple of occupied sites."""
    sign = 1
    t = list(occ)
    for kind, s in reversed(ops):
        if kind == "c":
            if s not in t:
                return None
            p = t.index(s)
            sign *= (-1) ** p
            t.pop(p)
        else:
            if s in t:
                return None
            p = sum(1 for x in t if x < s)
            sign *= (-1) ** p
            t.insert(p, s)
    return sign, tuple(t)


def occupations(occ, L):
    return tuple(1 if k in occ else 0 for k in range(L))


def reference_matrix(ops, L):
    """{(dest, src): sign} straight from the anticommutation."""
    out = {}
    for bits in range(1 << L):
        occ = tuple(k for k in range(L) if bits >> k & 1)
        got = apply_ops(ops, occ)
        if got is None:
            continue
        sign, dest = got
        out[(occupations(dest, L), occupations(occ, L))] = sign
    return out


def build_term(space, ops, mask=None):
    """Table from support-only states; mask from the counting rule."""
    support = sorted({s for _, s in ops})
    rule = {}
    for cfg in itertools.product(range(2), repeat=len(support)):
        occ = tuple(sorted(support[b] for b in range(len(support)) if cfg[b]))
        got = apply_ops(ops, occ)
        if got is None:
            continue
        sign, dest = got
        assert set(dest) <= set(support)
        rule[cfg] = (tuple(1 if s in dest else 0 for s in support), sign)
    if mask is None:
        mask = kernel.jw_mask(space, support, ops)
    return kernel.Term.from_map(space, support, rule, mask=mask)


def predicted_matrix(space, term, L):
    out = {}
    for bits in range(1 << L):
        st = tuple(bits >> k & 1 for k in range(L))
        got = reference_series.apply_term(space, term, {st: 1})
        for dest, amp in got.items():
            if amp:
                out[(dest, st)] = amp
    return out


def term_shapes(L):
    """Every shape that matters, including ones that do not conserve N."""
    out = []
    for i, j in itertools.permutations(range(L), 2):
        out.append((("cd", i), ("c", j)))
        out.append((("cd", i), ("cd", j)))
        out.append((("c", i), ("c", j)))
    for i, j in itertools.combinations(range(L), 2):
        out.append((("cd", i), ("c", i), ("cd", j), ("c", j)))
    for i in range(L):
        out.append((("cd", i),))
        out.append((("c", i),))
    for i, j, k in itertools.permutations(range(L), 3):
        out.append((("cd", i), ("cd", j), ("c", k)))
    for i, j, k, m in itertools.permutations(range(L), 4):
        if i < j:
            out.append((("cd", i), ("cd", j), ("c", k), ("c", m)))
    return out


@pytest.mark.parametrize("L", [L_SMALL, L_BIG])
def test_mask_reproduces_anticommutation(L):
    space = kernel.Space(L, 2)
    for ops in term_shapes(L):
        term = build_term(space, ops)
        assert predicted_matrix(space, term, L) == reference_matrix(ops, L), ops


def test_dropping_the_mask_breaks_it():
    """The negative control: without it the test above proves nothing."""
    L = L_BIG
    space = kernel.Space(L, 2)
    broken = 0
    for ops in term_shapes(L):
        term = build_term(space, ops, mask=0)
        if predicted_matrix(space, term, L) != reference_matrix(ops, L):
            broken += 1
    assert broken > 100


def test_hopping_masks_are_the_string_between_the_sites():
    space = kernel.Space(6, 2)
    mask = kernel.jw_mask(space, (1, 4), (("cd", 1), ("c", 4)))
    assert mask == (1 << 2) | (1 << 3)


def test_density_terms_carry_no_string():
    space = kernel.Space(6, 2)
    ops = (("cd", 1), ("c", 1), ("cd", 4), ("c", 4))
    assert kernel.jw_mask(space, (1, 4), ops) == 0


def test_mask_may_not_touch_the_support():
    space = kernel.Space(4, 2)
    with pytest.raises(ValueError):
        kernel.Term.from_map(space, (0, 1), {(0, 1): ((1, 0), 1)}, mask=1 << 1)


# --------------------------------------------------------------------------
# several fermion modes packed into one site
# --------------------------------------------------------------------------
#
# A spinful site holds two modes, and packing them into one d-state site is
# what lets the support and the Jordan-Wigner string be measured in physical
# sites rather than in orbitals.  Modes stay ordered (up_0, down_0, up_1, ...),
# which is the ordering the algebra above already assumes; the part of the
# string that falls *inside* a packed site is configuration-dependent and
# lands in the table, exactly as it does for a composite term.
#
# What the encodings below differ in is the grading.  |0>, |up>, |up down>,
# |down> has parity 0, 1, 0, 1 -- the digit modulo two, so the default works.
# The order anyone would write first, |0>, |up>, |down>, |up down>, does not;
# and the t-J site |0>, |up>, |down> cannot be made to, since no ordering of
# three digits makes two of them odd.  Those need the table.

SPINFUL = [(0, 0), (1, 0), (1, 1), (0, 1)]
SPINFUL_ALT = [(0, 0), (1, 0), (0, 1), (1, 1)]
TJ = [(0, 0), (1, 0), (0, 1)]


def packed_space(local, L, graded=True):
    parity = [(up + dn) % 2 for up, dn in local]
    return kernel.Space(L, len(local), parity=parity if graded else None)


def packed_digits(local, occ):
    """Occupations of the 2L modes -> packed digits, or None if unrepresentable."""
    index = {m: n for n, m in enumerate(local)}
    pairs = [(occ[2 * k], occ[2 * k + 1]) for k in range(len(occ) // 2)]
    if any(p not in index for p in pairs):
        return None
    return tuple(index[p] for p in pairs)


def packed_hop(space, local, i, j, spin):
    """c+_{i,spin} c_{j,spin} between packed sites, as one term.

    The table is built from support-only states, the mask covers the physical
    sites strictly between i and j, and configurations whose image leaves the
    local basis -- double occupancy on a t-J site -- are simply dropped, which
    is the projection those models are defined with.
    """
    ops = (("cd", 2 * i + spin), ("c", 2 * j + spin))
    support = tuple(sorted((i, j)))
    mask = sum(1 << k for k in range(space.L) if min(i, j) < k < max(i, j))
    rule = {}
    for cfg in itertools.product(range(len(local)), repeat=2):
        digits = [0] * space.L
        for b, s in enumerate(support):
            digits[s] = cfg[b]
        modes = [x for n in digits for x in local[n]]
        got = apply_ops(ops, tuple(k for k in range(2 * space.L) if modes[k]))
        if got is None:
            continue
        sign, dest = got
        end = packed_digits(local, occupations(dest, 2 * space.L))
        if end is None:
            continue
        rule[cfg] = (tuple(end[s] for s in support), sign)
    return kernel.Term.from_map(space, support, rule, mask=mask)


def packed_reference(local, ops, L):
    """{(dest, src): sign} from the mode algebra, read in packed digits."""
    out = {}
    for bits in range(1 << (2 * L)):
        occ = tuple(k for k in range(2 * L) if bits >> k & 1)
        src = packed_digits(local, occupations(occ, 2 * L))
        if src is None:
            continue
        got = apply_ops(ops, occ)
        if got is None:
            continue
        sign, dest = got
        end = packed_digits(local, occupations(dest, 2 * L))
        if end is not None:
            out[(end, src)] = sign
    return out


def packed_predicted(space, term, L):
    out = {}
    for st in itertools.product(range(space.d), repeat=L):
        for dest, amp in reference_series.apply_term(space, term, {st: 1}).items():
            if amp:
                out[(dest, st)] = amp
    return out


def packed_mismatches(local, L, graded=True):
    space = packed_space(local, L, graded=graded)
    bad = []
    for i, j in itertools.permutations(range(L), 2):
        for spin in (0, 1):
            term = packed_hop(space, local, i, j, spin)
            ops = (("cd", 2 * i + spin), ("c", 2 * j + spin))
            if (packed_predicted(space, term, L)
                    != packed_reference(local, ops, L)):
                bad.append((i, j, spin))
    return bad


@pytest.mark.parametrize("name,local", [("spinful", SPINFUL),
                                        ("spinful reordered", SPINFUL_ALT),
                                        ("t-J", TJ)])
def test_a_packed_site_reproduces_anticommutation(name, local):
    """Hops between packed sites, against the mode algebra over all of Fock space."""
    assert packed_mismatches(local, 3) == []
    assert packed_mismatches(local, 4) == []


def test_the_spinful_ordering_grades_itself():
    """|0>, |up>, |up down>, |down> has parity equal to the digit modulo two.

    That is why it needs no table, and why the string between two spinful sites
    can stay the popcount it is for spinless fermions.
    """
    assert [(up + dn) % 2 for up, dn in SPINFUL] == [n % 2 for n in range(4)]
    assert packed_mismatches(SPINFUL, 3, graded=False) == []


@pytest.mark.parametrize("name,local", [("spinful reordered", SPINFUL_ALT),
                                        ("t-J", TJ)])
def test_dropping_the_parity_table_breaks_the_other_orderings(name, local):
    """The negative control: without it these two are simply the wrong model."""
    d = len(local)
    assert [(up + dn) % 2 for up, dn in local] != [n % 2 for n in range(d)]
    assert packed_mismatches(local, 3, graded=False) != []
