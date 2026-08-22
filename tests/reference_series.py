"""Reference implementation of the graded series, in exact rationals.

Same inputs as `nlce.core.kernel`, same output, sparse dictionaries of Fractions
throughout and no modular arithmetic anywhere.  This is the definition the
engine is checked against; it is unusably slow past a handful of sites, which
is the whole reason the engine exists.

It interprets terms the way the engine does -- table over the support, times the
parity of the mask -- so it does not independently confirm that reading of a
term.  `test_operators.py` does that, against explicit anticommutation.
"""

from fractions import Fraction as F

ZERO = F(0)


def apply_term(space, term, vec):
    """{state: amp} -> {state: amp} for one term."""
    out = {}
    d = space.d
    for st, amp in vec.items():
        if not amp:
            continue
        idx, pw = 0, 1
        for s in term.support:
            idx += st[s] * pw
            pw *= d
        o = term.out[idx]
        if o < 0:
            continue
        c = term.coef[idx]
        if not c:
            continue
        if term.mask:
            par = sum(space.local_parity(k, st[k])
                      for k in range(space.L) if term.mask >> k & 1)
            if par % 2:
                c = -c
        ns = list(st)
        for s in term.support:
            ns[s] = o % d
            o //= d
        ns = tuple(ns)
        new = out.get(ns, ZERO) + amp * c
        if new:
            out[ns] = new
        elif ns in out:
            del out[ns]
    return out


def apply_operator(space, op, vec):
    out = {}
    for term in op:
        for st, amp in apply_term(space, term, vec).items():
            new = out.get(st, ZERO) + amp
            if new:
                out[st] = new
            elif st in out:
                del out[st]
    return out


def diagonal(problem, st):
    """The unperturbed energy of one state."""
    e = ZERO
    for c, op in problem.diagonal:
        if not c:
            continue
        val = 0
        for term in op:
            got = apply_term(problem.space, term, {st: F(1)})
            val += got.get(st, ZERO)
        e += c * val
    return e


def _keys(K, order, maxdeg):
    out = []

    def rec(k, cur):
        if k == K:
            if sum(cur[1:]) <= maxdeg:
                out.append(tuple(cur))
            return
        for e in range(order + 1 if k == 0 else maxdeg + 1):
            rec(k + 1, cur + [e])

    rec(0, [])
    return sorted(out, key=lambda e: (sum(e), e[0]))


def solve(problem, order, maxdeg=0):
    """{key: [[Fraction] * m] * m}, as `Problem.solve` returns."""
    sp = problem.space
    K = len(problem.perturbations)
    m = len(problem.model_space)
    keys = _keys(K, order, maxdeg)
    zero = tuple([0] * K)

    pstates = [tuple(st) for st, _ in problem.model_space]
    psigns = [1 if s > 0 else -1 for _, s in problem.model_space]
    inP = set(pstates)

    psi = {}
    h = {key: [[ZERO] * m for _ in range(m)] for key in keys}
    for j in range(m):
        psi[(j, zero)] = {pstates[j]: F(psigns[j])}
    for j in range(m):
        h[zero][j][j] = problem.ed

    for key in keys:
        if key == zero:
            continue
        for j in range(m):
            acc = {}
            for a in range(K):
                if key[a] < 1:
                    continue
                lower = list(key)
                lower[a] -= 1
                src = psi.get((j, tuple(lower)))
                if not src:
                    continue
                for st, amp in apply_operator(
                        sp, problem.perturbations[a], src).items():
                    new = acc.get(st, ZERO) + amp
                    if new:
                        acc[st] = new
                    elif st in acc:
                        del acc[st]

            for i in range(m):
                h[key][i][j] = psigns[i] * acc.get(pstates[i], ZERO)

            for u in keys:
                if u == zero or u == key:
                    continue
                if any(u[k] > key[k] for k in range(K)):
                    continue
                rest = tuple(key[k] - u[k] for k in range(K))
                for i in range(m):
                    c = h[u][i][j]
                    if not c:
                        continue
                    for st, amp in psi.get((i, rest), {}).items():
                        new = acc.get(st, ZERO) - c * amp
                        if new:
                            acc[st] = new
                        elif st in acc:
                            del acc[st]

            nxt = {}
            for st, amp in acc.items():
                if st in inP or not amp:
                    continue
                den = problem.ed - diagonal(problem, st)
                if den == 0:
                    raise ZeroDivisionError("degenerate denominator at %r" % (st,))
                nxt[st] = amp / den
            psi[(j, key)] = nxt

    return h


def series_mul(a, b, order):
    out = [ZERO] * (order + 1)
    for i in range(order + 1):
        if not a[i]:
            continue
        for j in range(order + 1 - i):
            if b[j]:
                out[i + j] += a[i] * b[j]
    return out


def series_inverse(a, order):
    out = [ZERO] * (order + 1)
    out[0] = F(1) / a[0]
    for n in range(1, order + 1):
        s = ZERO
        for k in range(1, n + 1):
            if a[k]:
                s += a[k] * out[n - k]
        out[n] = -s / a[0]
    return out


def _series(problem, order, op):
    """Right eigenvector series for the perturbation `op`."""
    sp = problem.space
    ref = tuple(problem.model_space[0][0])
    psi = [{ref: F(problem.model_space[0][1])}]
    E = [ZERO]
    for k in range(1, order + 1):
        acc = apply_operator(sp, op, psi[k - 1])
        E.append(acc.get(ref, ZERO))
        for m in range(1, k):
            if not E[m]:
                continue
            for st, amp in psi[k - m].items():
                new = acc.get(st, ZERO) - E[m] * amp
                if new:
                    acc[st] = new
                elif st in acc:
                    del acc[st]
        nxt = {}
        for st, amp in acc.items():
            if st == ref or not amp:
                continue
            den = problem.ed - diagonal(problem, st)
            if den == 0:
                raise ZeroDivisionError("degenerate denominator at %r" % (st,))
            nxt[st] = amp / den
        psi.append(nxt)
    return psi, E


def expectations(problem, order, observables):
    """<A> = <phi|A|psi>/<phi|psi> per observable, as `Problem.expectations`."""
    from nlce.core import kernel

    sp = problem.space
    rpsi, Er = _series(problem, order, problem.perturbations[0])
    lpsi, El = _series(problem, order, kernel.transpose(problem.perturbations[0]))
    assert Er == El, "left and right energies differ"

    def contract(left, right):
        out = [ZERO] * (order + 1)
        for i in range(order + 1):
            for j in range(order + 1 - i):
                acc = ZERO
                for st, c in left[i].items():
                    d = right[j].get(st)
                    if d:
                        acc += c * d
                if acc:
                    out[i + j] += acc
        return out

    inv = series_inverse(contract(lpsi, rpsi), order)
    out = []
    for obs in observables:
        if obs and isinstance(obs[0], kernel.Term):
            obs = [obs]
        applied = []
        for b in range(order + 1):
            vec = rpsi[b]
            for op in reversed(obs):
                vec = apply_operator(sp, op, vec)
            applied.append(vec)
        out.append(series_mul(contract(lpsi, applied), inv, order))
    return Er, out
