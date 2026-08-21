"""Chiral susceptibility versus the charge gap: the chiral-Mott question.

Two complementary readings of the same series:

  (i)  Dlog-Pade of chi_c itself: location of the divergence and the exponent
       gamma.  gamma close to 1 signals a simple pole, i.e. an isolated chiral
       level reaching zero (the CUT picture); a weaker singularity signals that
       chi_c is merely following the closing charge gap.

  (ii) the "chiral gap" 1/chi_c, a gap-like quantity that vanishes at the
       chiral instability and can be compared directly, approximant by
       approximant, with the charge gap Delta_K.
"""

import numpy as np

from nlce_triangular import critical
from nlce.analysis import series as analyze
from nlce.core.lattice import TRIANGULAR
from nlce_triangular.reports.loading import fit, rows

WINDOW = (0.2, 4.0)


def main(kind="bond", size=8, lattice="triangular", dirname=None,
         lat=TRIANGULAR, out=print):
    data = [r for r in rows(kind, size, lattice, dirname, lat) if "chi" in r]
    if not data:
        out("no chi results for %s clusters, size %d" % (kind, size))
        return []
    out("%-6s | %-24s | %-24s | %-10s"
        % ("V/U", "charge  (J/U)_c [range]", "chiral  (J/U)_c [range]",
           "gamma"))
    out("-" * 78)
    analysed = []
    for r in data:
        xu = r["xu"]
        sg = fit(r["dK"], xu)
        # (i) divergence of chi -- diverging=True, so the window is on gamma
        est = critical.estimates(r["chi"], euler=True, xu=xu,
                                 theta_window=WINDOW, diverging=True)
        if not est:
            est = critical.estimates(r["chi"], euler=False, xmax=0.4,
                                     theta_window=WINDOW, diverging=True)
        xs = [e[2] for e in est]
        gam = [e[3] for e in est]
        # (ii) zero of 1/chi
        inv = list(analyze.series_inverse(r["chi"]))
        est2 = critical.estimates(inv, euler=True, xu=xu, theta_window=WINDOW)
        nan = float("nan")
        out("%-6s | %.5f [%.5f,%.5f] | %.5f [%.5f,%.5f] | %.3f (n=%d)"
            % (r["v"], sg["xc"], sg["xc_lo"], sg["xc_hi"],
               np.median(xs) if xs else nan, min(xs) if xs else nan,
               max(xs) if xs else nan, np.median(gam) if gam else nan,
               len(xs)))
        analysed.append({"v": r["v"], "summary": sg, "xs": xs, "gamma": gam,
                         "inverse": est2, "chi": r["chi"]})

    out("")
    out("chi_c/N series:")
    for a in analysed:
        out("  V/U=%-6s %s" % (a["v"], "  ".join(str(z) for z in a["chi"])))

    out("")
    out("chiral minus charge instability (negative => CMI window):")
    for a in analysed:
        if not a["xs"]:
            continue
        sg = a["summary"]
        out("  V/U=%-6s  %+.5f   (charge spread %.5f, chiral spread %.5f)"
            % (a["v"], np.median(a["xs"]) - sg["xc"],
               sg["xc_hi"] - sg["xc_lo"], max(a["xs"]) - min(a["xs"])))
    return analysed
