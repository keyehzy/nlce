"""Neutral (chiral) gap versus charge gap: the chiral-Mott-insulator window.

Three quantities, all from the same eighth-order linked-cluster expansion:

  Delta_K(x)   charge gap = zero-momentum two-quasiparticle continuum edge
  chi_c(x)     static chiral susceptibility (diverges at the chiral instability)
  E_SMA(x)     = 2 m_0 / chi_c, a rigorous *upper bound* on the lowest chiral
               neutral excitation, which vanishes exactly where chi_c diverges

Because both Delta_K and E_SMA are gap-like series with the same analytic
structure (a physical zero on the positive axis, an unphysical singularity at
-lambda_u), the *difference* of their critical points is far better determined
than either separately: we therefore always compare them at matched series
length and matched [L/M].
"""
import glob
import pickle
from fractions import Fraction as F

import numpy as np

import analyze
import critical
import lce
import neutral
from lattice import TRIANGULAR

MATCHED = ((2, 2), (3, 2), (2, 3))


def load():
    out = {}
    for fn in glob.glob("res_tri_o8_v*.pkl"):
        r = pickle.load(open(fn, "rb"))
        out.setdefault(str(r["v"]), {})["gap"] = r
    for fn in glob.glob("chi_tri_nb8_v*.pkl"):
        r = pickle.load(open(fn, "rb"))
        out.setdefault(str(r["v"]), {})["chi"] = r
    for fn in glob.glob("m0_tri_nb8_v*.pkl"):
        r = pickle.load(open(fn, "rb"))
        out.setdefault(str(r["v"]), {})["m0"] = r
    return out


def analyse(v, d):
    g = d["gap"]
    xu, _ = critical.unfrustrated_xu(lce.gap_series(TRIANGULAR, g, lce.GAMMA))
    dK_full = list(lce.gap_series(TRIANGULAR, g, lce.KPT))
    out = {"v": v, "xu": xu, "dK": dK_full}
    if "chi" not in d:
        return out
    ch = list(d["chi"]["chi"])[:d["chi"]["reliable_order"] + 1]
    n = len(ch)
    out["chi"] = ch
    out["dK_matched"] = dK_full[:n]
    if "m0" in d:
        m0 = list(d["m0"]["m0"])[:d["m0"]["reliable_order"] + 1]
        out["m0"] = m0
        out["sma"] = neutral.sma_series(m0, ch, min(len(m0), n) - 1)
    return out


def zeros_matched(ser, xu):
    """Dlog-Pade critical point of a gap-like series, per matched [L/M]."""
    b = analyze.euler_transform(ser, xu)
    res = {}
    for L, M in MATCHED:
        if L + M >= len(analyze.series_derivative_log(b)):
            continue
        r = analyze.dlog_pade(b, L, M, 0.0, 1.0)
        if r is not None:
            res[(L, M)] = (analyze.x_of_w(r[0], xu), -r[1])
    return res


def main():
    data = load()
    rows = []
    for v in sorted(data, key=lambda s: float(F(s))):
        a = analyse(v, data[v])
        if "chi" not in a:
            continue
        xu = a["xu"]
        zc = zeros_matched(a["dK_matched"], xu)      # charge
        zx = zeros_matched(a["chi"], xu)             # chiral, from chi
        zs = zeros_matched(a["sma"], xu) if "sma" in a else {}
        rows.append((v, xu, zc, zx, zs, a))

    print("=" * 96)
    print("MATCHED-ORDER COMPARISON  (identical series length, Euler map, [L/M])")
    print("=" * 96)
    print("%-6s %-7s %-11s %-11s %-11s %-11s %-9s" %
          ("V/U", "[L/M]", "charge x_c", "chiral(chi)", "chiral(SMA)",
           "window", "znu/gamma"))
    summary = []
    for v, xu, zc, zx, zs, a in rows:
        ws = []
        for LM in MATCHED:
            if LM not in zc or LM not in zx:
                continue
            xg, znu = zc[LM]
            xx, gam = zx[LM]
            xs = zs.get(LM, (float("nan"), float("nan")))[0]
            ws.append(xx - xg)
            print("%-6s [%d/%d]   %-11.5f %-11.5f %-11.5f %+-11.5f %.2f/%.2f"
                  % (v, LM[0], LM[1], xg, xx, xs, xx - xg, znu, -gam))
        if ws:
            summary.append((v, float(np.mean(ws)), float(np.std(ws)),
                            np.mean([zc[LM][0] for LM in zc])))
        print("-" * 96)

    print()
    print("CHIRAL MOTT WINDOW  (chiral instability minus charge instability)")
    print("%-6s %-16s %-12s %-10s" % ("V/U", "window in J/U", "spread",
                                      "% of J_c"))
    for v, w, s, xg in summary:
        print("%-6s %+.5f        %.5f      %.2f%%" % (v, w, s, 100 * abs(w) / xg))

    print()
    print("SERIES")
    for v, xu, zc, zx, zs, a in rows:
        print("  V/U=%s  lambda_u=%.5f" % (v, xu))
        print("    Delta_K : %s" % "  ".join(str(z) for z in a["dK"]))
        print("    chi_c/N : %s" % "  ".join(str(z) for z in a["chi"]))
        if "m0" in a:
            print("    m0      : %s" % "  ".join(str(z) for z in a["m0"]))
            print("    E_SMA   : %s" % "  ".join(str(z) for z in a["sma"]))
    return rows


if __name__ == "__main__":
    main()
