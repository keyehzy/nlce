"""The Pauli transform, against the definition it is an optimisation of.

`pauli.decompose` replaces 4^n * 2^n matrix reads with a Walsh-Hadamard
transform per flip pattern.  That is the kind of rewrite which is either right
or silently produces a plausible operator, so it is checked both ways round:
against the naive trace formula, and by rebuilding the matrix from the
coefficients it returns.
"""

import random
from fractions import Fraction as F

import pytest

from nlce_kitaev import pauli

SINGLE = {
    "I": [[(F(1), F(0)), (F(0), F(0))], [(F(0), F(0)), (F(1), F(0))]],
    "X": [[(F(0), F(0)), (F(1), F(0))], [(F(1), F(0)), (F(0), F(0))]],
    "Y": [[(F(0), F(0)), (F(0), F(-1))], [(F(0), F(1)), (F(0), F(0))]],
    "Z": [[(F(1), F(0)), (F(0), F(0))], [(F(0), F(0)), (F(-1), F(0))]],
}


def cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def matrix_of(string):
    """The Pauli string as a dense matrix, by repeated Kronecker product.

    Spin p is bit p of the basis index, so the string is consumed from the
    right: the last letter is the outermost factor and the leading bit.
    """
    out = [[(F(1), F(0))]]
    for letter in reversed(string):
        small = SINGLE[letter]
        size = len(out)
        new = [[(F(0), F(0))] * (size * 2) for _ in range(size * 2)]
        for a in range(size):
            for b in range(size):
                for c in range(2):
                    for d in range(2):
                        new[a * 2 + c][b * 2 + d] = cmul(out[a][b], small[c][d])
        out = new
    return out


def rebuild(terms, n):
    size = 1 << n
    out = [[(F(0), F(0))] * size for _ in range(size)]
    for string, coef in terms.items():
        M = matrix_of(string)
        for a in range(size):
            for b in range(size):
                v = cmul(coef, M[a][b])
                out[a][b] = (out[a][b][0] + v[0], out[a][b][1] + v[1])
    return out


@pytest.mark.parametrize("n", [1, 2, 3])
def test_decompose_inverts_the_kronecker_product(n):
    """A random rational matrix, decomposed and put back together."""
    rng = random.Random(20 + n)
    size = 1 << n
    M = [[F(rng.randint(-6, 6), rng.randint(1, 5)) for _ in range(size)]
         for _ in range(size)]
    got = rebuild(pauli.decompose(M, n), n)
    for a in range(size):
        for b in range(size):
            assert got[a][b] == (M[a][b], F(0))


@pytest.mark.parametrize("string", ["I", "X", "Y", "Z", "XY", "ZI", "YZX"])
def test_a_pauli_string_decomposes_to_itself(string):
    got = pauli.decompose(matrix_of(string), len(string))
    assert got == {string: (F(1), F(0))}


def test_decompose_matches_the_trace_formula():
    """c_P = Tr(P M) / 2^n, done the slow way."""
    n, size = 3, 8
    rng = random.Random(7)
    M = [[F(rng.randint(-4, 4)) for _ in range(size)] for _ in range(size)]
    got = pauli.decompose(M, n)
    for code in range(4 ** n):
        string = "".join("IXYZ"[code >> (2 * p) & 3] for p in range(n))
        P = matrix_of(string)
        acc = (F(0), F(0))
        for a in range(size):
            for b in range(size):
                v = cmul(P[a][b], (M[b][a], F(0)))
                acc = (acc[0] + v[0], acc[1] + v[1])
        want = (F(acc[0], size), F(acc[1], size))
        assert got.get(string, (F(0), F(0))) == want


def test_multiply_follows_the_pauli_algebra():
    assert pauli.multiply("X", "Y") == (1, "Z")
    assert pauli.multiply("Y", "X") == (3, "Z")
    assert pauli.multiply("Y", "Z") == (1, "X")
    assert pauli.multiply("Z", "X") == (1, "Y")
    assert pauli.multiply("XY", "XY") == (0, "II")
    assert pauli.multiply("ZYYZ", "IIZY") == (0, "ZYXX")


def test_commute():
    assert pauli.commute("ZYYZII", "IIZYYZ")
    assert not pauli.commute("XI", "YI")
    assert pauli.commute("XX", "YY")


def test_format_puts_the_sign_on_the_coefficient():
    terms = {"II": (F(1, 32), F(0)), "ZY": (F(-1, 16), F(0))}
    assert pauli.format_operator(terms) == "1/32 * II  -  1/16 * ZY"
    assert pauli.format_operator({}) == "0"
    assert pauli.format_coefficient((F(0), F(-2))) == "-2j"
