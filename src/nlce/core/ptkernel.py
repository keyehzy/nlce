"""The perturbation-theory kernel: exact rational series, computed modularly.

`_ptkernel` is a compiled extension built at install time and there is no
fallback, by design.  The Python recursion that used to compute the same series
is a reference implementation now and lives with the tests, where it checks
this one; it is far too slow to run an expansion with, so keeping it reachable
in the library would only mean a run could silently take it.

Environment
-----------
NLCE_PT_CSR_GB  memory the stored hop graph may occupy before the solve
                switches to regenerating it per prime (default 4).
"""

import os
from fractions import Fraction as F

from nlce.core import _ptkernel

MAX_SITES = _ptkernel.MAX_SITES

MODES = {"auto": 0, "csr": 1, "matrix-free": 2}


def flint_version():
    return _ptkernel.flint_version


def gs_series(L, bonds, order, v=0, mode="auto", prime_bits=61,
              max_primes=1024, csr_budget_gb=None, report=None):
    """Mott ground-state series [E_0..E_order] as exact Fractions.

    `report`, if a dict, is filled with what the run cost: primes used and
    rejected, basis size, whether the hop graph was stored or regenerated, and
    the setup and solve times in seconds.
    """
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % sorted(MODES))
    if csr_budget_gb is None:
        csr_budget_gb = float(os.environ.get("NLCE_PT_CSR_GB", "4"))
    v = F(v)

    flat = []
    for i, j in bonds:
        flat += [int(i), int(j)]
    coeffs, info = _ptkernel.gs_series(
        int(L), flat, int(order), v.numerator, v.denominator, MODES[mode],
        int(prime_bits), int(max_primes), float(csr_budget_gb))

    if report is not None:
        report.update(info)
    return [F(c) for c in coeffs]
