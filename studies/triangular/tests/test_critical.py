"""Critical-point extraction for the frustrated triangular series.

The strategy -- locate the unfrustrated singularity, Euler-map it to infinity,
then take near-diagonal Dlog-Pade approximants and reject defective ones -- is
specific to these series, so it is tested here rather than in the library.
"""

import pytest

from nlce_triangular import critical


def test_unfrustrated_xu_falls_back_when_unfittable():
    """A series with nothing to fit must return the literature value."""
    xu, info = critical.unfrustrated_xu([1.0, 0.0])
    assert xu == pytest.approx(critical.XU_V0)
    assert info is None


def test_summary_returns_none_for_a_too_short_series():
    assert critical.summary([1.0, -2.0], verbose=False) is None


def test_convergence_is_empty_below_the_minimum_length():
    assert critical.convergence([1.0, -2.0, 3.0], kmin=5) == []


def test_estimates_reject_the_wrong_sign_of_exponent():
    """The exponent window is on the *physical* exponent, either way round.

    dlog_pade only sees f'/f, so a divergence and a zero differ by the sign of
    the residue.  `diverging=True` folds that in, which is why chi_c must pass
    it: read with the vanishing convention, every approximant is rejected for
    having the "wrong" sign and the whole chiral section comes out empty.

    Demonstrated on 1/(1 - x/0.1), a clean pole at x = 0.1 with gamma = 1.
    """
    pole = [(1 / 0.1) ** k for k in range(8)]
    diverging = critical.estimates(pole, xmax=0.45, diverging=True, minLM=1)
    assert diverging
    for _, _, xc, gamma in diverging:
        assert xc == pytest.approx(0.1)
        assert gamma == pytest.approx(1.0)
    assert critical.estimates(pole, xmax=0.45, diverging=False, minLM=1) == []


def test_estimates_need_enough_coefficients():
    """A five-term series supports no admissible near-diagonal approximant."""
    short = [24.0, 432.0, 2640.0, 31232.0, 303072.0]
    assert critical.estimates(short, xmax=0.45, diverging=True) == []
