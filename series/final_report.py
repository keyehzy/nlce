"""Assemble all series results into tables, a figure and a summary.

    python3 final_report.py               # bond clusters, order 8 / nb 8
    python3 final_report.py --sites 11    # site clusters, S=11

RELIABLE RANGE.  A site run is exact over its whole length at every V/U, so
`--sites` needs no caveat.  A bond run is exact through x^N (gap) and
x^(nb-2) (chiral) only at v = 0; at v != 0 the cluster weights arrive early
and the usable range is roughly halved -- order 8 reaches x^4, nb 8 reaches
x^3.  See series/nlce.py.  This script does not silently truncate the bond
results, because at v != 0 what is left is too short to yield a critical point
at all; it reports the reliable range alongside each series so the reader can
see how much of the input is doing the work.
"""
import argparse
import glob
import json
import pickle
from fractions import Fraction as F

import numpy as np

import analyze
import critical
import lce
from lattice import TRIANGULAR

HASAN_UJ = (8.2, 0.5)                      # |U/J|_c from Hasan et al.
HASAN_JU = (1 / 8.2, 0.5 / 8.2 ** 2)       # -> (J/U)_c = 0.1220(74)
CUT_JU = 0.13152                           # resummed 4th-order CUT value


def _load(pattern):
    out = []
    for fn in glob.glob(pattern):
        with open(fn, "rb") as f:
            out.append(pickle.load(f))
    out.sort(key=lambda r: float(r["v"]))
    return out


def load_gap(order=8, sites=None):
    if sites:
        return _load("res_site_tri_s%d_v*.pkl" % sites)
    return _load("res_tri_o%d_v*.pkl" % order)


def load_chi(nb=8, sites=None):
    if sites:
        return _load("chi_site_tri_s%d_v*.pkl" % sites)
    return _load("chi_tri_nb%d_v*.pkl" % nb)


def gap_reliable(r):
    """How many Delta_K coefficients this result actually determines.

    Site runs carry `reliable_order` and are exact over their whole length at
    any V/U.  Bond runs are exact through x^N at v = 0, but only through
    x^(ceil((N+2)/2)-1) at v != 0, the deficit d(n) = floor((n-1)/2) having
    been measured on the cluster weights.
    """
    if "reliable_order" in r:
        return r["reliable_order"] + 1
    n = r["order"]
    if F(r["v"]) == 0:
        return n + 1
    return -(-(n + 2) // 2)                 # ceil((n+2)/2)


def chi_reliable(r):
    """Same, for chi_c and m0: x^(nb-2) at v = 0, x^(ceil(nb/2)-1) otherwise."""
    if "nsites" in r:
        return r["reliable_order"] + 1
    nb = r["order"]
    if F(r["v"]) == 0:
        return nb - 1
    return -(-nb // 2)                      # ceil(nb/2)


def gap_table(results):
    rows = []
    for r in results:
        dK = lce.gap_series(TRIANGULAR, r, lce.KPT)
        dG = lce.gap_series(TRIANGULAR, r, lce.GAMMA)
        xu, uinfo = critical.unfrustrated_xu(dG)
        # too few coefficients and critical.summary has nothing to fit -- which
        # is itself the answer for a short run, so report it rather than crash
        s = critical.summary(dK, xu=xu, verbose=False)
        if s is None:
            nan = float("nan")
            s = {"xc": nan, "xc_lo": nan, "xc_hi": nan, "znu": nan,
                 "n_euler": 0, "xc_all": nan, "all_lo": nan, "all_hi": nan}
        conv = critical.convergence(dK, xu=xu, kmin=5)
        rows.append({"v": r["v"], "dK": dK, "dG": dG, "xu": xu,
                     "xu_range": uinfo, "s": s, "conv": conv,
                     "rel": gap_reliable(r)})
    return rows


def chi_table(chis, gaprows):
    rows = []
    gmap = {str(g["v"]): g for g in gaprows}
    for c in chis:
        # the run's own claim, which is exact for a site run and optimistic for
        # a bond run at v != 0; `rel` below records the honest figure
        n = c["reliable_order"]
        ser = list(c["chi"])[:n + 1]
        xu = gmap[str(c["v"])]["xu"] if str(c["v"]) in gmap else critical.XU_V0
        # chi_c diverges, so the admissible exponent is gamma > 0; without
        # diverging=True every approximant is rejected for having the "wrong"
        # sign and sections 3 and 4 come out empty.
        est = critical.estimates(ser, euler=True, xu=xu,
                                 theta_window=(0.3, 3.0), diverging=True)
        est_d = critical.estimates(ser, euler=False, xmax=0.45,
                                   theta_window=(0.3, 3.0), diverging=True)
        rows.append({"v": c["v"], "chi": ser, "xu": xu,
                     "euler": est, "direct": est_d, "rel": chi_reliable(c)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites", type=int,
                   help="use site-cluster results of this size instead of the "
                        "bond ones (exact at every V/U)")
    p.add_argument("--order", type=int, default=8, help="bond gap order")
    p.add_argument("--nb", type=int, default=8, help="bond chiral bond count")
    a = p.parse_args()

    gaps = load_gap(a.order, a.sites)
    if not gaps:
        raise SystemExit(
            "no gap results found for %s"
            % ("S=%d site clusters" % a.sites if a.sites
               else "order %d bond clusters" % a.order))
    src = ("site clusters, S=%d" % a.sites if a.sites
           else "bond clusters, order %d / nb %d" % (a.order, a.nb))
    gr = gap_table(gaps)
    lines = []
    P = lines.append
    P("# High-order strong-coupling (linked-cluster) results")
    P("")
    P("Model: H = J sum_<ij>(b+ b + h.c.) + (U/2) sum n(n-1) "
      "+ V sum_<ij> dn dn,  J>0 (frustrated), triangular lattice, n0 = 1.")
    P("Expansion parameter x = J/U; V enters the unperturbed energies, so each")
    P("V/U gives an exact rational series in x.")
    P("")
    P("Source: %s." % src)
    if a.sites:
        P("Site clusters: every coefficient below is exact at every V/U.")
    else:
        P("Bond clusters: exact through the full length at V/U = 0 only.  At")
        P("V/U != 0 the cluster weights arrive early and only the first few")
        P("coefficients are determined -- the 'reliable' figure on each series")
        P("below.  Coefficients past it are not noise, they are wrong; see")
        P("series/nlce.py, and prefer --sites.")
    P("")
    P("## 1. Charge gap at K (%s)" % src)
    for r in gr:
        P("")
        P("### V/U = %s" % r["v"])
        if r["rel"] < len(r["dK"]):
            P("!! %d of the %d coefficients below are reliable (x^0..x^%d);"
              % (r["rel"], len(r["dK"]), r["rel"] - 1))
            P("!! the fits use all of them, so they inherit the rest.")
        else:
            P("all %d coefficients reliable" % len(r["dK"]))
        P("Delta_K(x)/U:")
        for k, c in enumerate(r["dK"]):
            P("    x^%-2d  %-38s  %+.10g" % (k, c, float(c)))
        P("unfrustrated singularity  x_u = %.6f  (range %.6f-%.6f, z*nu=%.3f)"
          % (r["xu"], r["xu_range"][0], r["xu_range"][1], r["xu_range"][2]))
        s = r["s"]
        P("Euler Dlog-Pade:  (J/U)_c = %.5f   [%.5f, %.5f]  from %d approximants"
          % (s["xc"], s["xc_lo"], s["xc_hi"], s["n_euler"]))
        P("                  z*nu    = %.4f" % s["znu"])
        P("all (direct+euler) median = %.5f  [%.5f, %.5f]"
          % (s["xc_all"], s["all_lo"], s["all_hi"]))
        P("convergence with order:")
        for k, xc, lo, hi, znu, n in r["conv"]:
            P("    order %d:  %.5f  [%.5f, %.5f]  z*nu=%.3f  (%d)"
              % (k, xc, lo, hi, znu, n))

    P("")
    P("## 2. Summary table")
    P("")
    P("| V/U | (J/U)_c | range | (U/J)_c | z*nu | x_u |")
    P("|-----|---------|-------|---------|------|-----|")
    for r in gr:
        s = r["s"]
        P("| %s | %.4f | %.4f-%.4f | %.2f | %.3f | %.5f |"
          % (r["v"], s["xc"], s["xc_lo"], s["xc_hi"], 1 / s["xc"], s["znu"],
             r["xu"]))

    chis = load_chi(a.nb, a.sites)
    cr = []
    if chis:
        cr = chi_table(chis, gr)
        P("")
        P("## 3. Static chiral susceptibility  chi_c/N")
        for r in cr:
            P("")
            note = ("" if r["rel"] >= len(r["chi"])
                    else "  !! only x^0..x^%d reliable" % (r["rel"] - 1))
            P("### V/U = %s   (%d terms used)%s"
              % (r["v"], len(r["chi"]), note))
            P("chi_c/N: " + "  ".join(str(c) for c in r["chi"]))
            for tag, est in (("euler", r["euler"]), ("direct", r["direct"])):
                for L, M, xc, th in est:
                    P("    %-6s [%d/%d]  x_div = %.5f   gamma = %.4f"
                      % (tag, L, M, xc, th))
            if r["euler"]:
                xs = [e[2] for e in r["euler"]]
                P("    => chiral divergence at J/U = %.5f  [%.5f, %.5f]"
                  % (np.median(xs), min(xs), max(xs)))
        P("")
        P("## 4. Chiral vs charge instability")
        P("")
        P("| V/U | chiral J/U | charge J/U | difference |")
        P("|-----|-----------|-----------|------------|")
        gm = {str(g["v"]): g for g in gr}
        for r in cr:
            if not r["euler"]:
                continue
            xc_chi = float(np.median([e[2] for e in r["euler"]]))
            xc_g = gm[str(r["v"])]["s"]["xc"]
            P("| %s | %.4f | %.4f | %+.4f |"
              % (r["v"], xc_chi, xc_g, xc_chi - xc_g))

    P("")
    P("## 5. Comparison with experiment (Hasan et al.)")
    P("")
    s0 = gr[0]["s"]
    P("Experiment  |U/J|_c = %.1f +- %.1f   ->  (J/U)_c = %.4f +- %.4f"
      % (HASAN_UJ[0], HASAN_UJ[1], HASAN_JU[0], HASAN_JU[1]))
    P("This work   (J/U)_c = %.4f          ->  (U/J)_c = %.2f"
      % (s0["xc"], 1 / s0["xc"]))
    P("CUT (4th order, resummed)  (J/U)_c = %.5f -> (U/J)_c = %.2f"
      % (CUT_JU, 1 / CUT_JU))
    d_series = (s0["xc"] - HASAN_JU[0]) / HASAN_JU[1]
    d_cut = (CUT_JU - HASAN_JU[0]) / HASAN_JU[1]
    P("deviation from experiment: series %+.2f sigma_exp, CUT %+.2f sigma_exp"
      % (d_series, d_cut))

    txt = "\n".join(lines)
    open("RESULTS.md", "w").write(txt + "\n")
    print(txt)
    with open("results.json", "w") as f:
        json.dump({"source": src,
                   "sites": a.sites,
                   "gap": [{"v": str(r["v"]),
                            "dK": [str(c) for c in r["dK"]],
                            "dG": [str(c) for c in r["dG"]],
                            "reliable": r["rel"],
                            "xu": r["xu"], "xc": r["s"]["xc"],
                            "xc_lo": r["s"]["xc_lo"], "xc_hi": r["s"]["xc_hi"],
                            "znu": r["s"]["znu"]} for r in gr],
                   "chi": [{"v": str(r["v"]), "chi": [str(c) for c in r["chi"]],
                            "reliable": r["rel"],
                            "euler": r["euler"], "direct": r["direct"]}
                           for r in cr]}, f, indent=1)


if __name__ == "__main__":
    main()
