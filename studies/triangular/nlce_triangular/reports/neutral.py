"""Neutral (chiral) gap versus charge gap: the chiral-Mott-insulator window.

Three quantities, all from the same linked-cluster expansion:

  Delta_K(x)   charge gap = zero-momentum two-quasiparticle continuum edge
  chi_c(x)     static chiral susceptibility (diverges at the chiral instability)
  E_SMA(x)     = 2 m_0 / chi_c, a rigorous *upper bound* on the lowest chiral
               neutral excitation, which vanishes exactly where chi_c diverges

Because Delta_K and E_SMA are both gap-like series with the same analytic
structure (a physical zero on the positive axis, an unphysical singularity at
-lambda_u), the *difference* of their critical points is far better determined
than either separately: we therefore always compare them at matched series
length and matched [L/M], via `analysis.matched`.
"""

import numpy as np

from nlce.analysis.matched import MATCHED, matched_zeros
from nlce.core.lattice import TRIANGULAR
from nlce_triangular.reports.loading import rows

RULE = "=" * 96


def main(kind="bond", size=8, lattice="triangular", dirname=None,
         lat=TRIANGULAR, out=print):
    data = [r for r in rows(kind, size, lattice, dirname, lat) if "chi" in r]
    if not data:
        out("no chiral results for %s clusters, size %d" % (kind, size))
        return []

    analysed = []
    for r in data:
        analysed.append((r,
                         matched_zeros(r["dK_matched"], r["xu"]),   # charge
                         matched_zeros(r["chi"], r["xu"]),          # chi
                         matched_zeros(r["sma"], r["xu"]) if "sma" in r else {}))

    out(RULE)
    out("MATCHED-ORDER COMPARISON  (identical series length, Euler map, [L/M])")
    out(RULE)
    out("%-6s %-7s %-11s %-11s %-11s %-11s %-9s"
        % ("V/U", "[L/M]", "charge x_c", "chiral(chi)", "chiral(SMA)",
           "window", "znu/gamma"))
    summary = []
    for r, zc, zx, zs in analysed:
        windows = []
        for LM in MATCHED:
            if LM not in zc or LM not in zx:
                continue
            xg, znu = zc[LM]
            xx, gam = zx[LM]
            xs = zs.get(LM, (float("nan"), float("nan")))[0]
            windows.append(xx - xg)
            out("%-6s [%d/%d]   %-11.5f %-11.5f %-11.5f %+-11.5f %.2f/%.2f"
                % (r["v"], LM[0], LM[1], xg, xx, xs, xx - xg, znu, -gam))
        if windows:
            summary.append((r["v"], float(np.mean(windows)),
                            float(np.std(windows)),
                            np.mean([zc[LM][0] for LM in zc])))
        out("-" * 96)

    out("")
    out("CHIRAL MOTT WINDOW  (chiral instability minus charge instability)")
    out("%-6s %-16s %-12s %-10s"
        % ("V/U", "window in J/U", "spread", "% of J_c"))
    for v, w, s, xg in summary:
        out("%-6s %+.5f        %.5f      %.2f%%" % (v, w, s, 100 * abs(w) / xg))

    out("")
    out("SERIES")
    for r, zc, zx, zs in analysed:
        out("  V/U=%s  lambda_u=%.5f" % (r["v"], r["xu"]))
        out("    Delta_K : %s" % "  ".join(str(z) for z in r["dK"]))
        out("    chi_c/N : %s" % "  ".join(str(z) for z in r["chi"]))
        if "m0" in r:
            out("    m0      : %s" % "  ".join(str(z) for z in r["m0"]))
            out("    E_SMA   : %s" % "  ".join(str(z) for z in r["sma"]))
    return analysed
