"""Charge-gap series and its critical point, one V/U at a time.

Three independent readings of the same series -- truncation roots with a 1/k
(Neville) extrapolation, and Dlog-Pade approximants -- so that a critical point
is only believed when the three agree.
"""

import math

import numpy as np

from nlce import results
from nlce.analysis import series as analyze
from nlce.core.lattice import TRIANGULAR
from nlce_triangular.observables.energy import KPT, dispersion_series, gap_series


def brillouin_zone(n=48):
    """An n x n grid over the Brillouin zone of the triangular lattice."""
    b1 = (2 * math.pi, -2 * math.pi / math.sqrt(3))
    b2 = (0.0, 4 * math.pi / math.sqrt(3))
    return [(u * b1[0] + w * b2[0], u * b1[1] + w * b2[1])
            for u in (i / n for i in range(n))
            for w in (j / n for j in range(n))]


def eval_series(c, x):
    """Horner evaluation of a coefficient list at x."""
    s = 0.0
    for k in range(len(c) - 1, -1, -1):
        s = s * x + float(c[k])
    return s


def min_over_bz(res, x, n=48, lat=TRIANGULAR):
    """((min eps_p, its q), (min eps_h, its q)) at coupling x.

    Confirms that the gap really is smallest at K -- if the minimum wanders off
    the high-symmetry point, quoting Delta_K is the wrong thing to do.
    """
    best = [None, None]
    for q in brillouin_zone(n):
        for i, key in enumerate(("Hp", "Hh")):
            e = eval_series(dispersion_series(lat, res[key], q), x)
            if best[i] is None or e < best[i][0]:
                best[i] = (e, q)
    return tuple(best)


def main(kind="bond", size=8, lattice="triangular", dirname=None,
         lat=TRIANGULAR, out=print):
    runs = results.load("gap", kind, size, lattice, dirname)
    if not runs:
        out("no gap results for %s clusters, size %d" % (kind, size))
        return
    for res in runs:
        d = gap_series(lat, res, KPT)
        out("=" * 74)
        out("%s   order %d   V/U = %s" % (results.filename(
            "gap", kind, lattice, size, res["v"]), res["order"], res["v"]))
        out("  Delta_K(x)/U coefficients:")
        for k, c in enumerate(d):
            out("     x^%-2d  %-34s  %+.8g" % (k, c, float(c)))

        out("  truncation roots  x_c(k)  [Delta_k(x)=0]:")
        tr = analyze.truncation_roots(d, xmax=0.5)
        for k in sorted(tr):
            out("     k=%-2d  %.6f" % (k, tr[k]))
        tab = analyze.extrapolate_1overk(tr)
        out("  1/k extrapolation (Neville):")
        for lev, row in enumerate(tab[:5]):
            out("     level %d: %s"
                % (lev, " ".join("%.6f" % v2 for _, v2 in row)))

        out("  Dlog-Pade [L/M] of Delta:  (x_c, exponent z*nu)")
        est = analyze.best_pade_estimates(d, minLM=2, xmax=0.4)
        for L, M, xc, th in est:
            out("     [%d/%d]  x_c = %.6f   z*nu = %.4f" % (L, M, xc, th))
        if est:
            xcs = [e[2] for e in est]
            out("     Dlog-Pade mean x_c = %.6f  spread %.6f"
                % (np.mean(xcs), np.std(xcs)))
