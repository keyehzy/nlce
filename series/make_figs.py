"""Figures for the high-order series analysis."""
import glob
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze
import critical
import lce
from lattice import TRIANGULAR

HASAN = (0.1220, 0.0074)
CUT = 0.13152
CMF = 0.1052

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "figure.dpi": 150})


def best_pade(b, ws, prefer=((4, 4), (3, 4), (4, 3), (3, 3), (2, 3), (3, 2),
                            (2, 2), (1, 2), (2, 1))):
    """First approximant with no pole and monotone-decreasing values."""
    for L, M in prefer:
        if L + M >= len(b):
            continue
        ys = np.array([analyze.pade_eval(b, L, M, w) for w in ws])
        if not np.all(np.isfinite(ys)):
            continue
        if np.any(ys < -1e-3) or np.any(np.diff(ys) > 1e-6):
            continue
        return ys, L, M
    return None


def load_gap(order=8):
    rs = [pickle.load(open(f, "rb"))
          for f in glob.glob("res_tri_o%d_v*.pkl" % order)]
    rs.sort(key=lambda r: float(r["v"]))
    out = []
    for r in rs:
        dG = lce.gap_series(TRIANGULAR, r, lce.GAMMA)
        dK = lce.gap_series(TRIANGULAR, r, lce.KPT)
        xu, _ = critical.unfrustrated_xu(dG)
        s = critical.summary(dK, xu=xu, verbose=False)
        out.append({"v": float(r["v"]), "dK": dK, "xu": xu, "s": s})
    return out


def load_chi(gap):
    xus = {d["v"]: d["xu"] for d in gap}
    out = []
    for f in glob.glob("chi_tri_nb8_v*.pkl"):
        r = pickle.load(open(f, "rb"))
        v = float(r["v"])
        ser = list(r["chi"])[:r["reliable_order"] + 1]
        xu = xus.get(v, critical.XU_V0)
        est = critical.estimates(ser, euler=True, xu=xu,
                                 theta_window=(0.2, 4.0), diverging=True)
        out.append({"v": v, "chi": ser, "xu": xu, "est": est})
    out.sort(key=lambda d: d["v"])
    return out


def main():
    gap = load_gap()
    chi = load_chi(gap)
    n = 4 if chi else 2
    fig, ax = plt.subplots(1, n, figsize=(3.4 * n, 3.1))
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(gap)))

    # (a) resummed charge gap
    a = ax[0]
    for d, c in zip(gap, cols):
        b = analyze.euler_transform(d["dK"], d["xu"])
        xs = np.linspace(0, d["s"]["xc"] * 0.995, 300)
        ws = [analyze.w_of_x(x, d["xu"]) for x in xs]
        r = best_pade(b, ws)
        if r is None:
            continue
        a.plot(xs, r[0], color=c, label="$V/U=%.2f$" % d["v"])
        a.plot([d["s"]["xc"]], [0], "o", ms=3.5, color=c)
    a.set_xlabel("$J/U$")
    a.set_ylabel(r"$\Delta_K/U$")
    a.set_title("(a) resummed charge gap")
    a.legend(fontsize=6.5, frameon=False)
    a.set_ylim(0, 1.02)

    # (b) critical point vs V
    a = ax[1]
    vs = [d["v"] for d in gap]
    xc = [d["s"]["xc"] for d in gap]
    lo = [d["s"]["xc_lo"] for d in gap]
    hi = [d["s"]["xc_hi"] for d in gap]
    a.fill_between(vs, lo, hi, alpha=0.25, color="C0")
    a.plot(vs, xc, "o-", color="C0", ms=4, label="series, order 8")
    a.axhspan(HASAN[0] - HASAN[1], HASAN[0] + HASAN[1], color="C3", alpha=0.16)
    a.axhline(HASAN[0], color="C3", lw=1.0, label=r"Hasan $|U/J|_c=8.2(5)$")
    a.axhline(CUT, color="C2", ls="--", lw=1.0, label="CUT 4th order")
    a.axhline(CMF, color="0.4", ls=":", lw=1.0, label="cluster mean field")
    a.set_xlabel("$V/U$")
    a.set_ylabel("$(J/U)_c$")
    a.set_title("(b) charge instability")
    a.legend(fontsize=6.0, frameon=False, loc="lower left")

    if chi:
        # (c) chiral susceptibility
        a = ax[2]
        for d, c in zip(chi, cols):
            b = analyze.euler_transform(d["chi"], d["xu"])
            xd = np.median([e[2] for e in d["est"]]) if d["est"] else 0.11
            xs = np.linspace(0, xd * 0.98, 250)
            ws = [analyze.w_of_x(x, d["xu"]) for x in xs]
            ys = None
            for L, M in ((3, 3), (2, 3), (3, 2), (2, 2), (1, 2)):
                if L + M >= len(b):
                    continue
                t = np.array([analyze.pade_eval(b, L, M, w) for w in ws])
                if np.all(np.isfinite(t)) and np.all(t > 0):
                    ys = t
                    break
            if ys is None:
                continue
            a.semilogy(xs, ys, color=c, label="$V/U=%.2f$" % d["v"])
        a.set_xlabel("$J/U$")
        a.set_ylabel(r"$\chi_{\rm c}/N$")
        a.set_title("(c) chiral susceptibility")
        a.legend(fontsize=6.5, frameon=False)

        # (d) chiral vs charge instability
        a = ax[3]
        gv = {d["v"]: d["s"] for d in gap}
        vv, cc, clo, chi_hi = [], [], [], []
        for d in chi:
            if not d["est"]:
                continue
            xs2 = [e[2] for e in d["est"]]
            vv.append(d["v"])
            cc.append(np.median(xs2))
            clo.append(min(xs2))
            chi_hi.append(max(xs2))
        if vv:
            a.fill_between(vv, clo, chi_hi, alpha=0.22, color="C1")
            a.plot(vv, cc, "s-", color="C1", ms=4, label="chiral ($\\chi_c$)")
        a.fill_between(vs, lo, hi, alpha=0.22, color="C0")
        a.plot(vs, xc, "o-", color="C0", ms=4, label="charge ($\\Delta_K$)")
        a.set_xlabel("$V/U$")
        a.set_ylabel("$(J/U)_c$")
        a.set_title("(d) chiral vs charge")
        a.legend(fontsize=6.5, frameon=False)

    fig.tight_layout()
    fig.savefig("fig_series.pdf")
    fig.savefig("fig_series.png")
    print("wrote fig_series.pdf / .png")


if __name__ == "__main__":
    main()
