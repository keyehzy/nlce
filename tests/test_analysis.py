"""Series analysis: Pade, Dlog-Pade, the Euler map, matched approximants.

Pure numerics -- no model, no physical constants.  The critical-point strategy
that uses these lives with the study whose series it was designed for.
"""

import math
from fractions import Fraction as F

import pytest

from nlce.analysis import series as analyze
from nlce.analysis.matched import MATCHED, matched_zeros


def _geometric(n, r=0.5):
    """1/(1-rx) = sum (r x)^n -- a pole at x = 1/r, exponent 1."""
    return [r ** k for k in range(n)]


def test_pade_reproduces_a_rational_function():
    """[1/1] of 1/(1-x/2) must be exact."""
    c = _geometric(6)
    for x in (0.1, 0.5, 1.0):
        assert analyze.pade_eval(c, 1, 1, x) == pytest.approx(1 / (1 - 0.5 * x))


def test_dlog_pade_finds_a_simple_pole():
    """A geometric series diverges at x = 2 with exponent gamma = 1."""
    xc, residue = analyze.dlog_pade(_geometric(8), 1, 1, 0.0, 5.0)
    assert xc == pytest.approx(2.0, abs=1e-6)
    assert abs(residue) == pytest.approx(1.0, abs=1e-6)


def test_pade_declines_a_degenerate_approximant():
    """dln f/dx here is exactly [1/1]; [2/2] is singular, not merely poor.

    Returning None rather than a fitted-to-noise answer is what lets the
    critical-point search reject defective approximants.
    """
    assert analyze.pade(analyze.series_derivative_log(_geometric(8)), 2, 2) is None
    assert analyze.dlog_pade(_geometric(8), 2, 2, 0.0, 5.0) is None


def test_polyval_ascending_order():
    assert analyze.polyval_asc([1, 2, 3], 2) == 1 + 4 + 12


def test_tofloat_accepts_fractions():
    assert analyze.tofloat([F(1, 2), F(3, 4)]) == pytest.approx([0.5, 0.75])


def test_series_inverse_matches_multiplication():
    a = [2.0, 1.0, -0.5, 0.25]
    inv = analyze.series_inverse(a)
    prod = [sum(a[j] * inv[k - j] for j in range(k + 1))
            for k in range(len(a))]
    assert prod == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-12)


def test_euler_map_is_invertible():
    xu = 0.0378
    for x in (0.0, 0.05, 0.2):
        assert analyze.x_of_w(analyze.w_of_x(x, xu), xu) == pytest.approx(x)


def test_euler_map_sends_minus_xu_to_infinity():
    """The whole point of the map: the unphysical singularity leaves the disc."""
    xu = 0.0378
    assert abs(analyze.w_of_x(-xu + 1e-9, xu)) > 1e6


def test_truncation_roots_of_a_closing_gap():
    """Delta(x) = 1 - 2x has its root at x = 1/2 at every order."""
    roots = analyze.truncation_roots([1.0, -2.0, 0.0, 0.0], xmax=1.0)
    assert all(r == pytest.approx(0.5) for r in roots.values())


def test_matched_zeros_only_returns_requested_orders():
    ser = [1.0, -9.0, 27.0, -288.0, 3278.25, -1.0]
    got = matched_zeros(ser, 0.0378)
    assert set(got) <= set(MATCHED)
    for xc, exponent in got.values():
        assert math.isfinite(xc) and math.isfinite(exponent)


def test_matched_zeros_theta_window_rejects_defects():
    ser = [1.0, -9.0, 27.0, -288.0, 3278.25, -1.0]
    wide = matched_zeros(ser, 0.0378)
    narrow = matched_zeros(ser, 0.0378, theta=(10.0, 11.0))
    assert len(narrow) <= len(wide)
    assert narrow == {} or all(10.0 < abs(e) < 11.0 for _, e in narrow.values())

