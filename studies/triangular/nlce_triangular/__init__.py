"""Frustrated extended Bose-Hubbard model on the triangular lattice.

A worked study built on the `nlce` library: the observables, the analysis, the
reports and the stored results for

    H = J sum_<ij> (b+_i b_j + h.c.) + (U/2) sum_i n_i(n_i-1)
        + V sum_<ij> (n_i-1)(n_j-1)

at unit filling with J > 0 -- the frustrated sign.  The library knows nothing
about any of it: this package supplies the four observables as plug-ins, the
K-point current pattern that defines the chiral channel, and the critical-point
strategy that suits these particular series.
"""

__version__ = "1.0.0"
