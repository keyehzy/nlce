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
