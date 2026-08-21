"""Assemble every stored series into tables, a summary and a JSON dump.

RELIABLE RANGE.  A site run is exact over its whole length at every V/U, so it
needs no caveat.  A bond run is exact through x^N (gap) and x^(nb-2) (chiral)
only at V/U = 0; at V/U != 0 the cluster weights arrive early and the usable
range is roughly halved -- order 8 reaches x^4, nb 8 reaches x^3.  This report
does not silently truncate the bond results, because at V/U != 0 what is left
is too short to yield a critical point at all; it reports the reliable range
alongside each series so the reader can see how much of the input is doing the
work.  See `nlce.expansion.clusters`.
"""

import json
import os

import numpy as np

from nlce_triangular import critical
from nlce.core.lattice import TRIANGULAR
from nlce_triangular.reports.loading import fit, rows

HASAN_UJ = (8.2, 0.5)                      # |U/J|_c from Hasan et al.
HASAN_JU = (1 / 8.2, 0.5 / 8.2 ** 2)       # -> (J/U)_c = 0.1220(74)
CUT_JU = 0.13152                           # resummed 4th-order CUT value


def gap_table(data):
    out = []
    for r in data:
        # too few coefficients and there is nothing to fit -- which is itself
        # the answer for a short run, so report it rather than crash
        s = fit(r["dK"], r["xu"])
        out.append({"v": r["v"], "dK": r["dK"], "dG": r["dG"], "xu": r["xu"],
                    "xu_range": r["xu_range"], "s": s,
                    "conv": critical.convergence(r["dK"], xu=r["xu"], kmin=5),
                    "rel": r["exact_gap"]})
    return out


def chi_table(data):
    out = []
    for r in data:
        if "chi" not in r:
            continue
        # chi_c diverges, so the admissible exponent is gamma > 0; without
        # diverging=True every approximant is rejected for having the "wrong"
        # sign and sections 3 and 4 come out empty.
        common = dict(theta_window=(0.3, 3.0), diverging=True)
        out.append({
            "v": r["v"], "chi": r["chi"], "xu": r["xu"],
            "euler": critical.estimates(r["chi"], euler=True, xu=r["xu"],
                                        **common),
            "direct": critical.estimates(r["chi"], euler=False, xmax=0.45,
                                         **common),
            "rel": r["exact_chi"]})
    return out


def main(kind="bond", size=8, chi_size=None, lattice="triangular",
         dirname=None, lat=TRIANGULAR, outdir=".", out=print):
    data = rows(kind, size, lattice, dirname, lat, chi_size=chi_size)
    if not data:
        raise SystemExit("no gap results for %s clusters, size %d"
                         % (kind, size))
    nb = chi_size if chi_size is not None else size
    src = ("site clusters, S=%d" % size if kind == "site"
           else "bond clusters, order %d / nb %d" % (size, nb))
    gr = gap_table(data)
    cr = chi_table(data)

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
    if kind == "site":
        P("Site clusters: every coefficient below is exact at every V/U.")
    else:
        P("Bond clusters: exact through the full length at V/U = 0 only.  At")
        P("V/U != 0 the cluster weights arrive early and only the first few")
        P("coefficients are determined -- the 'reliable' figure on each series")
        P("below.  Coefficients past it are not noise, they are wrong; see")
        P("nlce/expansion/clusters.py, and prefer site clusters.")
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

    if cr:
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
        gm = {g["v"]: g for g in gr}
        for r in cr:
            if not r["euler"]:
                continue
            xc_chi = float(np.median([e[2] for e in r["euler"]]))
            xc_g = gm[r["v"]]["s"]["xc"]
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
    P("deviation from experiment: series %+.2f sigma_exp, CUT %+.2f sigma_exp"
      % ((s0["xc"] - HASAN_JU[0]) / HASAN_JU[1],
         (CUT_JU - HASAN_JU[0]) / HASAN_JU[1]))

    txt = "\n".join(lines)
    out(txt)
    _dump(outdir, src, kind, size, gr, cr)
    return txt


def _dump(outdir, src, kind, size, gr, cr):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump({"source": src, "kind": kind, "size": size,
                   "gap": [{"v": str(r["v"]),
                            "dK": [str(c) for c in r["dK"]],
                            "dG": [str(c) for c in r["dG"]],
                            "reliable": r["rel"], "xu": r["xu"],
                            "xc": r["s"]["xc"], "xc_lo": r["s"]["xc_lo"],
                            "xc_hi": r["s"]["xc_hi"], "znu": r["s"]["znu"]}
                           for r in gr],
                   "chi": [{"v": str(r["v"]),
                            "chi": [str(c) for c in r["chi"]],
                            "reliable": r["rel"], "euler": r["euler"],
                            "direct": r["direct"]} for r in cr]}, f, indent=1)
