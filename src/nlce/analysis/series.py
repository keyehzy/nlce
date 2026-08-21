"""Series-analysis tools: Pade, Dlog-Pade, truncation-root extrapolation."""


import numpy as np


def tofloat(s):
    return np.array([float(c) for c in s], dtype=float)


# --------------------------------------------------------------------------
# Pade
# --------------------------------------------------------------------------

def pade(coeffs, L, M):
    """[L/M] Pade approximant of sum coeffs[n] x^n.  Returns (num, den) as
    numpy poly coefficient arrays in ascending order (den[0] = 1)."""
    a = tofloat(coeffs)
    assert L + M < len(a), "not enough coefficients"
    if M == 0:
        return a[:L + 1].copy(), np.array([1.0])
    A = np.zeros((M, M))
    rhs = np.zeros(M)
    for i in range(M):
        for j in range(M):
            k = L + 1 + i - (j + 1)
            A[i, j] = a[k] if 0 <= k < len(a) else 0.0
        rhs[i] = -a[L + 1 + i]
    try:
        b = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        return None
    den = np.concatenate([[1.0], b])
    num = np.zeros(L + 1)
    for i in range(L + 1):
        s = 0.0
        for j in range(min(i, M) + 1):
            s += den[j] * a[i - j]
        num[i] = s
    return num, den


def polyval_asc(c, x):
    return np.polyval(c[::-1], x)


def pade_eval(coeffs, L, M, x):
    r = pade(coeffs, L, M)
    if r is None:
        return np.nan
    num, den = r
    d = polyval_asc(den, x)
    if abs(d) < 1e-300:
        return np.nan
    return polyval_asc(num, x) / d


def series_derivative_log(coeffs):
    """Coefficients of  d/dx ln f(x)  =  f'/f."""
    a = tofloat(coeffs)
    n = len(a)
    fp = np.array([(i + 1) * a[i + 1] for i in range(n - 1)])
    # divide fp by f as a power series
    out = np.zeros(n - 1)
    for i in range(n - 1):
        s = fp[i]
        for j in range(1, i + 1):
            s -= a[j] * out[i - j]
        out[i] = s / a[0]
    return out


def dlog_pade(coeffs, L, M, xmin=0.0, xmax=1.0):
    """Return (x_c, exponent) from the [L/M] Dlog-Pade approximant.

    f ~ (x_c - x)^(-theta)  =>  dln f/dx has a simple pole at x_c with
    residue theta.  We report theta.
    """
    d = series_derivative_log(coeffs)
    r = pade(d, L, M)
    if r is None:
        return None
    num, den = r
    roots = np.roots(den[::-1])
    best = None
    for z in roots:
        if abs(z.imag) > 1e-7 * max(1.0, abs(z.real)):
            continue
        x = z.real
        if not (xmin < x < xmax):
            continue
        if best is None or x < best:
            best = x
    if best is None:
        return None
    # residue of num/den at x = best
    dden = np.polyder(den[::-1])
    res = polyval_asc(num, best) / np.polyval(dden, best)
    return best, -res


# --------------------------------------------------------------------------
# truncation roots (Elstner's 1/k extrapolation)
# --------------------------------------------------------------------------

def truncation_roots(coeffs, xmax=1.0):
    """x_c(k): smallest positive real root of the order-k truncation."""
    a = tofloat(coeffs)
    out = {}
    for k in range(1, len(a)):
        p = a[:k + 1]
        rts = np.roots(p[::-1])
        cand = [z.real for z in rts
                if abs(z.imag) < 1e-9 * max(1.0, abs(z.real))
                and 1e-6 < z.real < xmax]
        if cand:
            out[k] = min(cand)
    return out


def extrapolate_1overk(xc):
    """Neville-style 1/k extrapolation of the sequence x_c(k)."""
    ks = sorted(xc)
    seq = [(k, xc[k]) for k in ks]
    table = [seq]
    while len(table[-1]) > 1:
        prev = table[-1]
        new = []
        for i in range(len(prev) - 1):
            k1, v1 = prev[i]
            k2, v2 = prev[i + 1]
            # fit v = v_inf + a/k  using the two points
            vinf = (v2 * k2 - v1 * k1) / (k2 - k1)
            new.append((k2, vinf))
        table.append(new)
    return table


def kt_analysis(coeffs, L, M):
    """Kosterlitz-Thouless-type analysis: Pade of ln^2 Delta ~ 1/(x_KT - x)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# summing a series
# --------------------------------------------------------------------------

def best_pade_estimates(coeffs, minLM=2, xmax=1.0):
    """All Dlog-Pade [L/M] estimates with L,M >= minLM."""
    d = len(series_derivative_log(coeffs))   # number of dlog coefficients
    out = []
    for L in range(minLM, d):
        for M in range(minLM, d):
            if L + M >= d:
                continue
            r = dlog_pade(coeffs, L, M, 0.0, xmax)
            if r is not None:
                out.append((L, M, r[0], r[1]))
    return out


# --------------------------------------------------------------------------
# Euler / conformal transform
#
# The frustrated (x>0) series is dominated by the *unfrustrated* Mott
# transition at x = -x_u (x_u = 0.037785 on the triangular lattice), which is
# much closer to the origin than the physical frustrated critical point.  The
# map
#            x = x_u * w / (1 - w)        <=>   w = x / (x + x_u)
# sends x = -x_u to w = infinity, so the transformed series is controlled by
# the physical singularity alone.
# --------------------------------------------------------------------------

def euler_transform(coeffs, xu):
    """Re-expand f(x) in w where x = xu*w/(1-w)."""
    a = tofloat(coeffs)
    N = len(a) - 1
    # powers of x(w) as series in w:  x(w) = xu*(w + w^2 + w^3 + ...)
    xw = np.zeros(N + 1)
    xw[1:] = xu
    out = np.zeros(N + 1)
    out[0] = a[0]
    cur = np.zeros(N + 1)
    cur[0] = 1.0
    for n in range(1, N + 1):
        new = np.zeros(N + 1)
        for i in range(N + 1):
            if cur[i] == 0.0:
                continue
            for j in range(1, N + 1 - i):
                new[i + j] += cur[i] * xw[j]
        cur = new
        out += a[n] * cur
    return out


def w_of_x(x, xu):
    return x / (x + xu)


def x_of_w(w, xu):
    return xu * w / (1.0 - w)


def euler_dlog_pade(coeffs, xu, minLM=2):
    """Dlog-Pade estimates of the critical point after the Euler transform."""
    b = euler_transform(coeffs, xu)
    out = []
    d = len(series_derivative_log(b))
    for L in range(minLM, d):
        for M in range(minLM, d):
            if L + M >= d:
                continue
            r = dlog_pade(b, L, M, 0.0, 1.0)
            if r is None:
                continue
            wc, th = r
            out.append((L, M, x_of_w(wc, xu), th))
    return out


def euler_truncation_roots(coeffs, xu):
    b = euler_transform(coeffs, xu)
    rts = truncation_roots(b, xmax=1.0)
    return {k: x_of_w(w, xu) for k, w in rts.items()}


def euler_pade_eval(coeffs, xu, L, M, x):
    """Sum a series at x by Pade in the Euler variable."""
    b = euler_transform(coeffs, xu)
    return pade_eval(b, L, M, w_of_x(x, xu))


def series_inverse(a):
    """1/f as a float power series (a[0] must be non-zero).

    The float counterpart of `core.pt.series_inverse`, for analysing a stored
    series rather than building one.
    """
    a = tofloat(a)
    n = len(a)
    out = np.zeros(n)
    out[0] = 1.0 / a[0]
    for k in range(1, n):
        s = 0.0
        for j in range(1, k + 1):
            s += a[j] * out[k - j]
        out[k] = -s / a[0]
    return out
