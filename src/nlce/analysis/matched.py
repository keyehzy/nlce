"""Matched-approximant comparison of two gap-like series.

Delta_K and E_SMA have the same analytic structure -- a physical zero on the
positive axis and an unphysical singularity at -x_u -- so the *difference* of
their critical points is far better determined than either separately, provided
both are read off at the same series length and the same [L/M].  Reports that
compare a chiral scale against a charge scale must therefore go through here
rather than through independent best-approximant searches.
"""

from nlce.analysis import series as analyze

#: the near-diagonal approximants short chi/m0 series can actually support
MATCHED = ((2, 2), (3, 2), (2, 3))


def matched_zeros(ser, xu, orders=MATCHED, theta=None):
    """{(L, M): (x_c, exponent)} over `orders`, in the Euler-mapped variable.

    `theta`, if given, is an (lo, hi) window on |exponent| that rejects
    approximants with an unphysical residue -- the signature of a pole-zero
    defect.
    """
    b = analyze.euler_transform(ser, xu)
    nd = len(analyze.series_derivative_log(b))
    out = {}
    for L, M in orders:
        if L + M >= nd:
            continue
        r = analyze.dlog_pade(b, L, M, 0.0, 1.0)
        if r is None:
            continue
        if theta is not None and not theta[0] < abs(r[1]) < theta[1]:
            continue
        out[(L, M)] = (analyze.x_of_w(r[0], xu), -r[1])
    return out
