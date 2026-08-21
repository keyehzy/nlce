"""Figure: neutral (chiral) gap versus charge gap -- the chiral Mott window."""
import glob
import pickle
from fractions import Fraction as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze
import critical
import lce
import neutral
from lattice import TRIANGULAR

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "figure.dpi": 150})
MATCHED = ((2, 2), (3, 2), (2, 3))


def collect():
    out = {}
    for pat, key in (("res_tri_o8_v*.pkl", "gap"),
                     ("chi_tri_nb8_v*.pkl", "chi"),
                     ("m0_tri_nb8_v*.pkl", "m0")):
        for fn in glob.glob(pat):
            r = pickle.load(open(fn, "rb"))
            out.setdefault(str(r["v"]), {})[key] = r
    rows = []
    for v in sorted(out, key=lambda s: float(F(s))):
        d = out[v]
        if "gap" not in d or "chi" not in d:
            continue
        g = d["gap"]
        xu, _ = critical.unfrustrated_xu(lce.gap_series(TRIANGULAR, g,
                                                        lce.GAMMA))
        ch = list(d["chi"]["chi"])[:d["chi"]["reliable_order"] + 1]
        dK = list(lce.gap_series(TRIANGULAR, g, lce.KPT))[:len(ch)]
        sma = None
        if "m0" in d:
            m = list(d["m0"]["m0"])[:d["m0"]["reliable_order"] + 1]
            n = min(len(m), len(ch)) - 1
            sma = neutral.sma_series(m, ch, n)
        rows.append({"v": float(F(v)), "xu": xu, "dK": dK, "chi": ch,
                     "sma": sma})
    return rows


def zeros(ser, xu, theta=(0.3, 1.6)):
    """Matched Dlog-Pade critical points, rejecting unphysical residues."""
    b = analyze.euler_transform(ser, xu)
    out = {}
    for L, M in MATCHED:
        if L + M >= len(analyze.series_derivative_log(b)):
            continue
        r = analyze.dlog_pade(b, L, M, 0.0, 1.0)
        if r and theta[0] < abs(r[1]) < theta[1]:
            out[(L, M)] = analyze.x_of_w(r[0], xu)
    return out


def main():
    rows = collect()
    if not rows:
        print("no data")
        return
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.2))

    # (a) neutral gap bound vs charge gap at V=0
    a = ax[0]
    r0 = rows[0]
    xu = r0["xu"]
    bg = analyze.euler_transform(r0["dK"], xu)
    xs = np.linspace(0, 0.113, 300)
    ws = [analyze.w_of_x(x, xu) for x in xs]
    a.plot(xs, [analyze.pade_eval(bg, 2, 3, w) for w in ws], "C0-",
           label=r"$\Delta_K$ (charge / continuum edge)")
    if r0["sma"] is not None:
        bs = analyze.euler_transform(r0["sma"], xu)
        a.plot(xs, [analyze.pade_eval(bs, 2, 3, w) for w in ws], "C1--",
               label=r"$E_{\rm SMA}$ (neutral chiral, upper bound)")
    a.set_xlabel("$J/U$")
    a.set_ylabel("energy $/U$")
    a.set_title("(a) neutral vs charge gap, $V=0$")
    a.legend(fontsize=6.5, frameon=False)
    a.set_ylim(0, 1.02)

    # (b) chi_c
    a = ax[1]
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(rows)))
    for r, c in zip(rows, cols):
        b = analyze.euler_transform(r["chi"], r["xu"])
        zc = zeros(r["chi"], r["xu"])
        xd = np.median(list(zc.values())) if zc else 0.11
        xs = np.linspace(0, xd * 0.985, 250)
        ys = [analyze.pade_eval(b, 2, 3, analyze.w_of_x(x, r["xu"]))
              for x in xs]
        if np.all(np.isfinite(ys)) and np.all(np.array(ys) > 0):
            a.semilogy(xs, ys, color=c, label="$V/U=%.2f$" % r["v"])
    a.set_xlabel("$J/U$")
    a.set_ylabel(r"$\chi_{\rm c}/N$")
    a.set_title("(b) chiral susceptibility")
    a.legend(fontsize=6.5, frameon=False)

    # (c) matched-approximant window vs V
    a = ax[2]
    vs, ws_, es = [], [], []
    for r in rows:
        zg = zeros(r["dK"], r["xu"])
        zx = zeros(r["chi"], r["xu"])
        if not zg or not zx:
            continue
        vs.append(r["v"])
        ws_.append(np.median(list(zx.values())) - np.median(list(zg.values())))
        es.append(np.std(list(zx.values())))
    if vs:
        a.errorbar(vs, np.array(ws_) * 1e3, yerr=np.array(es) * 1e3,
                   fmt="o-", color="C3", ms=4, capsize=2)
        a.axhline(0, color="0.5", lw=0.8)
        a.set_xlabel("$V/U$")
        a.set_ylabel(r"$10^3\,[(J/U)_{\rm chiral}-(J/U)_{\rm charge}]$")
        a.set_title("(c) chiral Mott window")
    fig.tight_layout()
    fig.savefig("fig_neutral.pdf")
    fig.savefig("fig_neutral.png")
    print("wrote fig_neutral.pdf/.png ; window vs V:",
          list(zip(vs, ["%.5f" % w for w in ws_])))


if __name__ == "__main__":
    main()
