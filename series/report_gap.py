"""Analysis of the frustrated-triangular charge-gap series."""
import glob
import math
import pickle
import sys

import numpy as np

import analyze
import lce
from lattice import TRIANGULAR


def bz_scan(res, n=61):
    """Minimum over the Brillouin zone of eps_p and eps_h, evaluated by
    summing the (float) series at a given x."""
    qs = []
    for i in range(n):
        for j in range(n):
            u, w = i / n, j / n
            # reciprocal lattice of e1=(1,0), e2=(1/2,sqrt3/2)
            b1 = (2 * math.pi, -2 * math.pi / math.sqrt(3))
            b2 = (0.0, 4 * math.pi / math.sqrt(3))
            qs.append((u * b1[0] + w * b2[0], u * b1[1] + w * b2[1]))
    return qs


def eval_series(c, x):
    s = 0.0
    for k in range(len(c) - 1, -1, -1):
        s = s * x + float(c[k])
    return s


def min_over_bz(res, x, n=48):
    qs = bz_scan(res, n)
    bp = bh = None
    argp = argh = None
    for q in qs:
        ep = eval_series(lce.dispersion_series(TRIANGULAR, res["Hp"], q), x)
        eh = eval_series(lce.dispersion_series(TRIANGULAR, res["Hh"], q), x)
        if bp is None or ep < bp:
            bp, argp = ep, q
        if bh is None or eh < bh:
            bh, argh = eh, q
    return (bp, argp), (bh, argh)


def main():
    files = sorted(glob.glob("res_tri_o*_v*.pkl"))
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    for fn in files:
        res = pickle.load(open(fn, "rb"))
        order, v = res["order"], res["v"]
        d = lce.gap_series(TRIANGULAR, res, lce.KPT)
        print("=" * 74)
        print("%s   order %d   V/U = %s" % (fn, order, v))
        print("  Delta_K(x)/U coefficients:")
        for k, c in enumerate(d):
            print("     x^%-2d  %-34s  %+.8g" % (k, c, float(c)))

        print("  truncation roots  x_c(k)  [Delta_k(x)=0]:")
        tr = analyze.truncation_roots(d, xmax=0.5)
        for k in sorted(tr):
            print("     k=%-2d  %.6f" % (k, tr[k]))
        tab = analyze.extrapolate_1overk(tr)
        print("  1/k extrapolation (Neville):")
        for lev, row in enumerate(tab[:5]):
            print("     level %d: %s" % (lev, " ".join("%.6f" % v2
                                                       for _, v2 in row)))

        print("  Dlog-Pade [L/M] of Delta:  (x_c, exponent z*nu)")
        est = analyze.best_pade_estimates(d, minLM=2, xmax=0.4)
        for L, M, xc, th in est:
            print("     [%d/%d]  x_c = %.6f   z*nu = %.4f" % (L, M, xc, th))
        if est:
            xcs = [e[2] for e in est]
            print("     Dlog-Pade mean x_c = %.6f  spread %.6f"
                  % (np.mean(xcs), np.std(xcs)))


if __name__ == "__main__":
    main()
