"""Exact Pauli-string algebra on n spins.

The reports need to say what operator the engine produced, not just print a
matrix, so every block of the effective Hamiltonian is resolved in the basis of
Pauli strings.  That is a change of basis on 4^n operators, and doing it by
brute force costs 4^n * 2^n matrix reads -- already a minute at n = 7, which is
absurd for what is meant to be the cheap part of the study.

It factorises instead.  Write a string as a flip pattern f (the spins carrying
X or Y) and a sign pattern S (the spins carrying Z or Y).  Then

    P|b> = i^|f & S| (-1)^|b & S| |b ^ f>

so for fixed f the coefficient of every string is

    c(f, S) = i^|f & S| / 2^n  *  sum_b (-1)^|b & S| M[b][b ^ f]

and the sum over b is a Walsh-Hadamard transform of the single diagonal
M[b][b ^ f].  One transform per flip pattern brings the whole decomposition to
n * 4^n additions of rationals, with no multiplications and so no loss of
exactness.

Coefficients come back as (real, imaginary) pairs of Fractions.  Both halves
are wanted: a real matrix has imaginary coefficients on any string with an odd
number of Ys, and a Bloch effective Hamiltonian is not Hermitian in general, so
neither can be assumed away.

Position p of a string is spin p, counting from the left.
"""

from fractions import Fraction as F

LETTERS = "IXYZ"
ZERO = (F(0), F(0))

#: letter as (carries a flip, carries a sign)
_CODE = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
_LETTER = {v: k for k, v in _CODE.items()}

#: i^k, k = 0..3
_UNIT = [(F(1), F(0)), (F(0), F(1)), (F(-1), F(0)), (F(0), F(-1))]


def _pair(v):
    return v if isinstance(v, tuple) else (F(v), F(0))


def _wht(v):
    """w[S] = sum_b (-1)^|b & S| v[b], in place on a copy."""
    w = list(v)
    h = 1
    n = len(w)
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a, b = w[j], w[j + h]
                w[j] = (a[0] + b[0], a[1] + b[1])
                w[j + h] = (a[0] - b[0], a[1] - b[1])
        h *= 2
    return w


def string_of(f, s, n):
    return "".join(_LETTER[(f >> p & 1, s >> p & 1)] for p in range(n))


def decompose(matrix, n):
    """{string: (re, im)} with matrix = sum_P c_P P, dropping zeros.

    Entries are Fractions, or (re, im) pairs of them for a complex matrix.
    """
    size = 1 << n
    if len(matrix) != size:
        raise ValueError("a %d-spin matrix has %d rows, got %d"
                         % (n, size, len(matrix)))
    out = {}
    for f in range(size):
        diag = [_pair(matrix[b][b ^ f]) for b in range(size)]
        if not any(re or im for re, im in diag):
            continue
        for s, (re, im) in enumerate(_wht(diag)):
            if not re and not im:
                continue
            ur, ui = _UNIT[bin(f & s).count("1") % 4]
            c = (F(re * ur - im * ui, size), F(re * ui + im * ur, size))
            if c != ZERO:
                out[string_of(f, s, n)] = c
    return out


#: p * q as (k, letter) with the phase i^k
_MUL = {}
for _a in LETTERS:
    _MUL[("I", _a)] = _MUL[(_a, "I")] = (0, _a)
for _a in "XYZ":
    _MUL[(_a, _a)] = (0, "I")
for _a, _b, _c in (("X", "Y", "Z"), ("Y", "Z", "X"), ("Z", "X", "Y")):
    _MUL[(_a, _b)] = (1, _c)
    _MUL[(_b, _a)] = (3, _c)


def multiply(p, q):
    """(k, string) for p * q, the phase being i^k."""
    if len(p) != len(q):
        raise ValueError("strings of different length")
    k, out = 0, []
    for a, b in zip(p, q):
        j, c = _MUL[(a, b)]
        k += j
        out.append(c)
    return k % 4, "".join(out)


def commute(p, q):
    """Whether two Pauli strings commute."""
    return sum(1 for a, b in zip(p, q)
               if a != "I" and b != "I" and a != b) % 2 == 0


def identity(n):
    return "I" * n


def format_coefficient(c):
    re, im = c
    if not im:
        return str(re)
    if not re:
        return "%sj" % im
    return "%s%+sj" % (re, im)


def format_operator(terms, zero="0"):
    """A decomposition as `c * STRING + ...`, identity first then by string."""
    items = sorted(terms.items(), key=lambda kv: (kv[0].strip("I") != "", kv[0]))
    return format_sum([(s, c) for s, c in items], zero)


def format_sum(items, zero="0"):
    """[(name, coefficient)] as `-1/16 * Q0  +  3/128 * Q1`."""
    parts = []
    for name, c in items:
        text = "%s * %s" % (format_coefficient(_abs(c)), name)
        if not parts:
            parts.append(("-" if _negative(c) else "") + text)
        else:
            parts.append("%s  %s" % ("-" if _negative(c) else "+", text))
    return "  ".join(parts) if parts else zero


def _negative(c):
    re, im = c
    return re < 0 or (not re and im < 0)


def _abs(c):
    return (-c[0], -c[1]) if _negative(c) else c
