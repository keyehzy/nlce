"""Critical-point extraction from the frustrated charge-gap series.

The frustrated (x>0) series is controlled by the *unfrustrated* Mott
transition at x = -x_u, about three times closer to the origin than the
physical frustrated critical point, so plain truncation roots do not converge.
We therefore

  * locate x_u for each V from the same data (the Gamma-point gap analysed at
    negative x, i.e. the unfrustrated model),
  * apply the Euler map  x = x_u w/(1-w), which sends x = -x_u to infinity,
  * take near-diagonal Dlog-Pade approximants in w,
  * and discard defective approximants: a spurious pole between the origin and
    the estimated critical point, or a residue outside the physical window
    (a pole-zero defect shows up as an exponent indistinguishable from zero).

The direct (untransformed) approximants are kept as an independent check.
"""

import numpy as np

import analyze

XU_V0 = 0.037785      # unfrustrated triangular t_c at V=0 (Elstner & Monien)
THETA_MIN, THETA_MAX = 0.25, 1.40


def _has_defect(work, L, M, zc, eps=1e-9):
    d = analyze.series_derivative_log(work)
    r = analyze.pade(d, L, M)
    if r is None:
        return True
    num, den = r
    for z in np.roots(den[::-1]):
        if abs(z.imag) < 1e-7 and eps < z.real < zc - eps:
            return True
    return False


def estimates(coeffs, nterms=None, xmax=0.45, near_diagonal=1, minLM=2,
              euler=False, xu=XU_V0, theta_window=(THETA_MIN, THETA_MAX),
              diverging=False):
    """Admissible Dlog-Pade estimates, as (L, M, x_c, exponent) tuples.

    The exponent reported is the physical, positive one: z*nu for a quantity
    that vanishes at x_c (the gap -- the default), gamma for one that diverges
    (chi_c and m0 -- pass diverging=True).  dlog_pade sees only f'/f, so the
    two cases differ by the sign of the residue; folding that in here lets
    `theta_window` mean the same physical window for both.
    """
    c = list(coeffs)[:nterms] if nterms else list(coeffs)
    work = analyze.euler_transform(c, xu) if euler else c
    lim = 1.0 if euler else xmax
    nd = len(analyze.series_derivative_log(work))
    out = []
    for L in range(minLM, nd):
        for M in range(minLM, nd):
            if L + M >= nd or abs(L - M) > near_diagonal:
                continue
            r = analyze.dlog_pade(work, L, M, 0.0, lim)
            if r is None:
                continue
            zc, th = r
            theta = th if diverging else -th
            if theta_window and not (theta_window[0] <= theta <= theta_window[1]):
                continue
            if _has_defect(work, L, M, zc):
                continue
            xc = analyze.x_of_w(zc, xu) if euler else zc
            out.append((L, M, xc, theta))
    return out


def unfrustrated_xu(gamma_coeffs, default=XU_V0):
    """Locate the unfrustrated critical point (the nearby unphysical
    singularity of the frustrated series) from the Gamma-point gap."""
    t = [c * (-1) ** k for k, c in enumerate(gamma_coeffs)]
    est = estimates(t, xmax=0.15)
    if not est:
        return default, None
    xs = [e[2] for e in est]
    return float(np.median(xs)), (float(np.min(xs)), float(np.max(xs)),
                                  float(np.median([e[3] for e in est])))


def summary(coeffs, xu=XU_V0, nterms=None, verbose=True):
    rows = []
    for eu in (True, False):
        for L, M, xc, th in estimates(coeffs, nterms=nterms, euler=eu, xu=xu):
            rows.append(("euler" if eu else "direct", L, M, xc, th))
    eu = [r for r in rows if r[0] == "euler"]
    if verbose:
        print("  %-6s %-7s %-10s %-8s" % ("basis", "[L/M]", "x_c", "z*nu"))
        for b, L, M, xc, th in rows:
            print("  %-6s [%d/%d]   %-10.6f %-8.4f" % (b, L, M, xc, th))
    if not eu:
        return None
    xs = np.array([r[3] for r in eu])
    ts = np.array([r[4] for r in eu])
    allx = np.array([r[3] for r in rows])
    # A given [L/M] approximant is fixed as soon as L+M+1 coefficients exist,
    # so the meaningful convergence signal is the subset with the largest
    # L+M -- the approximants that only the longest series makes available.
    top = max(r[1] + r[2] for r in eu)
    hi_set = [r for r in eu if r[1] + r[2] >= top - 1]
    hx = np.array([r[3] for r in hi_set])
    ht = np.array([r[4] for r in hi_set])
    return {"xc": float(np.median(hx)),
            "xc_lo": float(hx.min()), "xc_hi": float(hx.max()),
            "znu": float(np.median(ht)), "n_euler": len(hi_set),
            "xc_allapp": float(np.median(xs)),
            "xc_allapp_lo": float(xs.min()), "xc_allapp_hi": float(xs.max()),
            "xc_all": float(np.median(allx)),
            "all_lo": float(allx.min()), "all_hi": float(allx.max()),
            "n_all": len(rows), "all": rows, "top": top}


def convergence(coeffs, xu=XU_V0, kmin=5):
    out = []
    for n in range(kmin + 1, len(coeffs) + 1):
        s = summary(coeffs, xu=xu, nterms=n, verbose=False)
        if s:
            out.append((n - 1, s["xc"], s["xc_lo"], s["xc_hi"], s["znu"],
                        s["n_euler"]))
    return out
