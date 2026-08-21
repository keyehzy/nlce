"""Analysis of the static chiral susceptibility and the chiral-vs-charge
instability (the chiral Mott insulator question).

Two complementary readings of the same series:

  (i)  Dlog-Pade of chi_c itself: location of the divergence and the exponent
       gamma.  gamma close to 1 signals a simple pole, i.e. an isolated
       chiral level reaching zero (the CUT picture); a weaker singularity
       signals that chi_c is merely following the closing charge gap.

  (ii) the "chiral gap" 1/chi_c, a gap-like quantity that vanishes at the
       chiral instability and can be compared directly, approximant by
       approximant, with the charge gap Delta_K.
"""
import glob
import pickle

import numpy as np

import analyze
import critical
import lce
from lattice import TRIANGULAR


def series_inverse(a):
    a = analyze.tofloat(a)
    n = len(a)
    out = np.zeros(n)
    out[0] = 1.0 / a[0]
    for k in range(1, n):
        s = 0.0
        for j in range(1, k + 1):
            s += a[j] * out[k - j]
        out[k] = -s / a[0]
    return out


def load():
    gaps = {}
    for fn in glob.glob("res_tri_o8_v*.pkl"):
        r = pickle.load(open(fn, "rb"))
        gaps[str(r["v"])] = r
    chis = {}
    for fn in glob.glob("chi_tri_nb8_v*.pkl"):
        r = pickle.load(open(fn, "rb"))
        chis[str(r["v"])] = r
    return gaps, chis


def main():
    gaps, chis = load()
    print("%-6s | %-24s | %-24s | %-10s" %
          ("V/U", "charge  (J/U)_c [range]", "chiral  (J/U)_c [range]",
           "gamma"))
    print("-" * 78)
    rows = []
    from fractions import Fraction as Fr
    for key in sorted(chis, key=lambda s: float(Fr(s))):
        g = gaps[key]
        dG = lce.gap_series(TRIANGULAR, g, lce.GAMMA)
        dK = lce.gap_series(TRIANGULAR, g, lce.KPT)
        xu, _ = critical.unfrustrated_xu(dG)
        sg = critical.summary(dK, xu=xu, verbose=False)

        c = chis[key]
        n = c["reliable_order"]
        ser = list(c["chi"])[:n + 1]
        # (i) divergence of chi -- diverging=True, so the window is on gamma
        est = critical.estimates(ser, euler=True, xu=xu,
                                 theta_window=(0.2, 4.0), diverging=True)
        if not est:
            est = critical.estimates(ser, euler=False, xmax=0.4,
                                     theta_window=(0.2, 4.0), diverging=True)
        xs = [e[2] for e in est]
        gam = [e[3] for e in est]
        # (ii) zero of 1/chi
        inv = series_inverse(ser)
        est2 = critical.estimates(list(inv), euler=True, xu=xu,
                                  theta_window=(0.2, 4.0))
        print("%-6s | %.5f [%.5f,%.5f] | %.5f [%.5f,%.5f] | %.3f (n=%d)" %
              (key, sg["xc"], sg["xc_lo"], sg["xc_hi"],
               np.median(xs) if xs else float("nan"),
               min(xs) if xs else float("nan"),
               max(xs) if xs else float("nan"),
               np.median(gam) if gam else float("nan"), len(xs)))
        rows.append((key, sg, xs, gam, est2, ser))

    print()
    print("chi_c/N series:")
    for key, sg, xs, gam, est2, ser in rows:
        print("  V/U=%-6s %s" % (key, "  ".join(str(z) for z in ser)))

    print()
    print("chiral minus charge instability (negative => CMI window):")
    for key, sg, xs, gam, est2, ser in rows:
        if not xs:
            continue
        d = np.median(xs) - sg["xc"]
        print("  V/U=%-6s  %+.5f   (charge spread %.5f, chiral spread %.5f)"
              % (key, d, sg["xc_hi"] - sg["xc_lo"], max(xs) - min(xs)))


if __name__ == "__main__":
    main()
