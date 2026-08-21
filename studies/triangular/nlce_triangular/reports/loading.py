"""Joining the several observables of one run into per-V/U rows.

Every report wants the same thing -- the gap, chi_c and m_0 of a given cluster
kind and size, lined up by V/U -- so the join lives here instead of in five
slightly different glob loops.
"""

from fractions import Fraction as F

from nlce import results
from nlce_triangular import critical
from nlce.core.lattice import TRIANGULAR
from nlce_triangular.observables.chiral import sma_series
from nlce_triangular.observables.energy import GAMMA, KPT, gap_series

_NAN = float("nan")
#: what a critical-point fit degrades to when the series is too short to fit.
#: A short run genuinely has no critical point, which is an answer worth
#: printing -- so reports substitute this rather than crashing.
EMPTY_FIT = {"xc": _NAN, "xc_lo": _NAN, "xc_hi": _NAN, "znu": _NAN,
             "n_euler": 0, "xc_all": _NAN, "all_lo": _NAN, "all_hi": _NAN}
EMPTY_RANGE = (_NAN, _NAN, _NAN)


def fit(dK, xu):
    """`critical.summary`, or a NaN-filled stand-in for an unfittable series."""
    return critical.summary(dK, xu=xu, verbose=False) or dict(EMPTY_FIT)


def channels(kind="bond", size=8, lattice="triangular", dirname=None,
             which=("gap", "chi", "m0"), chi_size=None):
    """{str(V/U): {observable: result}} for the observables that are stored.

    `chi_size` lets the chiral runs come from a different cluster size than the
    gap -- the bond gap is often carried one order further than chi_c, which
    needs the extra decorated classes.
    """
    out = {}
    for obs in which:
        n = size if obs == "gap" or chi_size is None else chi_size
        for r in results.load(obs, kind, n, lattice, dirname):
            out.setdefault(str(r["v"]), {})[obs] = r
    return out


def rows(kind="bond", size=8, lattice="triangular", dirname=None,
         lat=TRIANGULAR, chi_size=None):
    """Per-V/U analysis rows, sorted by V/U.

    Each row carries the full charge-gap series `dK`, the unfrustrated
    singularity `xu` that the Euler map needs, and -- where the chiral runs
    exist -- chi_c, m_0 and E_SMA truncated to the coefficients they actually
    determine, with `dK_matched` cut to the same length so the two can be
    compared approximant by approximant.
    """
    data = channels(kind, size, lattice, dirname, chi_size=chi_size)
    out = []
    for v in sorted(data, key=lambda s: float(F(s))):
        d = data[v]
        if "gap" not in d:
            continue
        g = d["gap"]
        xu, xu_range = critical.unfrustrated_xu(gap_series(lat, g, GAMMA))
        # None when the Gamma series is too short to locate the unphysical
        # singularity; the Euler map still works, on the default x_u
        xu_range = xu_range or EMPTY_RANGE
        row = {"v": v, "vf": float(F(v)), "xu": xu, "xu_range": xu_range,
               "gap": g, "dK": list(gap_series(lat, g, KPT)),
               "dG": list(gap_series(lat, g, GAMMA)),
               "rel_gap": results.reliable(g), "exact_gap": results.exact(g)}
        if "chi" in d:
            ch = results.reliable(d["chi"], "chi")
            row["chi"] = ch
            row["rel_chi"] = len(ch)
            row["exact_chi"] = results.exact(d["chi"])
            row["dK_matched"] = row["dK"][:len(ch)]
            if "m0" in d:
                m0 = results.reliable(d["m0"], "m0")
                row["m0"] = m0
                row["sma"] = sma_series(m0, ch, min(len(m0), len(ch)) - 1)
        out.append(row)
    return out
