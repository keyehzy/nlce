"""Publication figures.

Two panels-of-plots, both driven from the same stored runs:

  series   (a) resummed charge gap, (b) charge instability vs V/U,
           (c) chiral susceptibility, (d) chiral vs charge instability
  neutral  (a) neutral gap bound vs charge gap, (b) chi_c,
           (c) the matched-approximant chiral Mott window vs V/U

Panels are skipped rather than faked when the underlying runs are absent.
"""

import os

import matplotlib
matplotlib.use("Agg")            # figures are written, never shown
import matplotlib.pyplot as plt
import numpy as np

from nlce_triangular import critical
from nlce.analysis import series as analyze
from nlce.analysis.matched import matched_zeros
from nlce.core.lattice import TRIANGULAR
from nlce_triangular.reports.loading import rows

HASAN = (0.1220, 0.0074)
CUT = 0.13152
CMF = 0.1052
CHI_WINDOW = (0.2, 4.0)
#: exponent window that rejects pole-zero defects in the matched comparison
THETA = (0.3, 1.6)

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


def _positive_pade(b, ws, prefer=((3, 3), (2, 3), (3, 2), (2, 2), (1, 2))):
    """First approximant that stays finite and positive -- for a log axis."""
    for L, M in prefer:
        if L + M >= len(b):
            continue
        t = np.array([analyze.pade_eval(b, L, M, w) for w in ws])
        if np.all(np.isfinite(t)) and np.all(t > 0):
            return t
    return None


def _euler_grid(row, xmax, n):
    xs = np.linspace(0, xmax, n)
    return xs, [analyze.w_of_x(x, row["xu"]) for x in xs]


def _prepare(kind, size, lattice, dirname, lat, chi_size=None):
    """Rows with the fitted critical points every panel needs."""
    data = rows(kind, size, lattice, dirname, lat, chi_size=chi_size)
    for r in data:
        r["s"] = critical.summary(r["dK"], xu=r["xu"], verbose=False)

        if "chi" in r:
            r["est"] = critical.estimates(r["chi"], euler=True, xu=r["xu"],
                                          theta_window=CHI_WINDOW,
                                          diverging=True)
    return [r for r in data if r["s"]]


def series_figure(kind="bond", size=8, chi_size=None, lattice="triangular",
                  dirname=None, lat=TRIANGULAR, outdir=".", out=print):
    data = _prepare(kind, size, lattice, dirname, lat, chi_size)
    if not data:
        out("no gap results for %s clusters, size %d" % (kind, size))
        return None
    chi = [r for r in data if "chi" in r]
    n = 4 if chi else 2
    fig, ax = plt.subplots(1, n, figsize=(3.4 * n, 3.1))
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(data)))

    a = ax[0]
    for r, c in zip(data, cols):
        b = analyze.euler_transform(r["dK"], r["xu"])
        xs, ws = _euler_grid(r, r["s"]["xc"] * 0.995, 300)
        got = best_pade(b, ws)
        if got is None:
            continue
        a.plot(xs, got[0], color=c, label="$V/U=%.2f$" % r["vf"])
        a.plot([r["s"]["xc"]], [0], "o", ms=3.5, color=c)
    a.set_xlabel("$J/U$")
    a.set_ylabel(r"$\Delta_K/U$")
    a.set_title("(a) resummed charge gap")
    a.legend(fontsize=6.5, frameon=False)
    a.set_ylim(0, 1.02)

    a = ax[1]
    vs = [r["vf"] for r in data]
    xc = [r["s"]["xc"] for r in data]
    lo = [r["s"]["xc_lo"] for r in data]
    hi = [r["s"]["xc_hi"] for r in data]
    a.fill_between(vs, lo, hi, alpha=0.25, color="C0")
    a.plot(vs, xc, "o-", color="C0", ms=4,
           label="series, %s %d" % ("order" if kind == "bond" else "S", size))
    a.axhspan(HASAN[0] - HASAN[1], HASAN[0] + HASAN[1], color="C3", alpha=0.16)
    a.axhline(HASAN[0], color="C3", lw=1.0, label=r"Hasan $|U/J|_c=8.2(5)$")
    a.axhline(CUT, color="C2", ls="--", lw=1.0, label="CUT 4th order")
    a.axhline(CMF, color="0.4", ls=":", lw=1.0, label="cluster mean field")
    a.set_xlabel("$V/U$")
    a.set_ylabel("$(J/U)_c$")
    a.set_title("(b) charge instability")
    a.legend(fontsize=6.0, frameon=False, loc="lower left")

    if chi:
        a = ax[2]
        for r, c in zip(chi, cols):
            b = analyze.euler_transform(r["chi"], r["xu"])
            xd = np.median([e[2] for e in r["est"]]) if r["est"] else 0.11
            xs, ws = _euler_grid(r, xd * 0.98, 250)
            ys = _positive_pade(b, ws)
            if ys is None:
                continue
            a.semilogy(xs, ys, color=c, label="$V/U=%.2f$" % r["vf"])
        a.set_xlabel("$J/U$")
        a.set_ylabel(r"$\chi_{\rm c}/N$")
        a.set_title("(c) chiral susceptibility")
        a.legend(fontsize=6.5, frameon=False)

        a = ax[3]
        vv, cc, clo, chh = [], [], [], []
        for r in chi:
            if not r["est"]:
                continue
            xs2 = [e[2] for e in r["est"]]
            vv.append(r["vf"])
            cc.append(np.median(xs2))
            clo.append(min(xs2))
            chh.append(max(xs2))
        if vv:
            a.fill_between(vv, clo, chh, alpha=0.22, color="C1")
            a.plot(vv, cc, "s-", color="C1", ms=4, label=r"chiral ($\chi_c$)")
        a.fill_between(vs, lo, hi, alpha=0.22, color="C0")
        a.plot(vs, xc, "o-", color="C0", ms=4, label=r"charge ($\Delta_K$)")
        a.set_xlabel("$V/U$")
        a.set_ylabel("$(J/U)_c$")
        a.set_title("(d) chiral vs charge")
        a.legend(fontsize=6.5, frameon=False)

    return _save(fig, outdir, "fig_series", out)


def neutral_figure(kind="bond", size=8, chi_size=None, lattice="triangular",
                   dirname=None, lat=TRIANGULAR, outdir=".", out=print):
    data = [r for r in rows(kind, size, lattice, dirname, lat,
                            chi_size=chi_size) if "chi" in r]
    if not data:
        out("no chiral results for %s clusters, size %d" % (kind, size))
        return None
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.2))

    # (a) neutral gap bound vs charge gap at the smallest V/U
    a = ax[0]
    r0 = data[0]
    xs, ws = np.linspace(0, 0.113, 300), None
    ws = [analyze.w_of_x(x, r0["xu"]) for x in xs]
    bg = analyze.euler_transform(r0["dK"], r0["xu"])
    a.plot(xs, [analyze.pade_eval(bg, 2, 3, w) for w in ws], "C0-",
           label=r"$\Delta_K$ (charge / continuum edge)")
    if "sma" in r0:
        bs = analyze.euler_transform(r0["sma"], r0["xu"])
        a.plot(xs, [analyze.pade_eval(bs, 2, 3, w) for w in ws], "C1--",
               label=r"$E_{\rm SMA}$ (neutral chiral, upper bound)")
    a.set_xlabel("$J/U$")
    a.set_ylabel("energy $/U$")
    a.set_title("(a) neutral vs charge gap, $V=%s$" % r0["v"])
    a.legend(fontsize=6.5, frameon=False)
    a.set_ylim(0, 1.02)

    # (b) chi_c
    a = ax[1]
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(data)))
    for r, c in zip(data, cols):
        b = analyze.euler_transform(r["chi"], r["xu"])
        zc = matched_zeros(r["chi"], r["xu"], theta=THETA)
        xd = np.median([z[0] for z in zc.values()]) if zc else 0.11
        xs = np.linspace(0, xd * 0.985, 250)
        ys = [analyze.pade_eval(b, 2, 3, analyze.w_of_x(x, r["xu"]))
              for x in xs]
        if np.all(np.isfinite(ys)) and np.all(np.array(ys) > 0):
            a.semilogy(xs, ys, color=c, label="$V/U=%.2f$" % r["vf"])
    a.set_xlabel("$J/U$")
    a.set_ylabel(r"$\chi_{\rm c}/N$")
    a.set_title("(b) chiral susceptibility")
    a.legend(fontsize=6.5, frameon=False)

    # (c) matched-approximant window vs V
    a = ax[2]
    vs, windows, errs = [], [], []
    for r in data:
        zg = matched_zeros(r["dK"], r["xu"], theta=THETA)
        zx = matched_zeros(r["chi"], r["xu"], theta=THETA)
        if not zg or not zx:
            continue
        gx = [z[0] for z in zg.values()]
        cx = [z[0] for z in zx.values()]
        vs.append(r["vf"])
        windows.append(np.median(cx) - np.median(gx))
        errs.append(np.std(cx))
    if vs:
        a.errorbar(vs, np.array(windows) * 1e3, yerr=np.array(errs) * 1e3,
                   fmt="o-", color="C3", ms=4, capsize=2)
        a.axhline(0, color="0.5", lw=0.8)
        a.set_xlabel("$V/U$")
        a.set_ylabel(r"$10^3\,[(J/U)_{\rm chiral}-(J/U)_{\rm charge}]$")
        a.set_title("(c) chiral Mott window")
    paths = _save(fig, outdir, "fig_neutral", out)
    out("window vs V: %s"
        % list(zip(vs, ["%.5f" % w for w in windows])))
    return paths


def _save(fig, outdir, stem, out):
    os.makedirs(outdir, exist_ok=True)
    fig.tight_layout()
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "%s.%s" % (stem, ext))
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    out("wrote %s" % " / ".join(paths))
    return paths
