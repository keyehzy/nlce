"""Reference ground-state series, in exact rational arithmetic.

This is the recursion the library used to run: sparse dictionaries of Fractions
over the occupation basis, dividing exactly by the resolvent denominator at
every state and every order.  It is the definition the compiled kernel is
checked against, and it is only that -- it is two orders of magnitude too slow
to run an expansion with, which is why it is here and not in `nlce.core`.

It is deliberately independent of `nlce_triangular.pt`: a reference that shares the
hopping and the resolvent with the code under test agrees with it for the wrong
reason.  Only the sign and normalisation conventions are shared, and those are
stated in `nlce/core/pt.py`.
"""

from fractions import Fraction as F

ZERO = F(0)


def hop(cluster_bonds, vec):
    """sum_<ij> (b^dag_i b_j + b^dag_j b_i) on a sparse vector.

    In the similarity-transformed basis the amplitude for moving a boson from j
    to i is n_j, the occupation of the source site in the source state.
    """
    out = {}
    for st, amp in vec.items():
        if not amp:
            continue
        for i, j in cluster_bonds:
            for src, dst in ((j, i), (i, j)):
                if st[src] == 0:
                    continue
                ns = list(st)
                ns[dst] += 1
                ns[src] -= 1
                ns = tuple(ns)
                new = out.get(ns, ZERO) + amp * st[src]
                if new:
                    out[ns] = new
                elif ns in out:
                    del out[ns]
    return out


def e0(bonds, st, v):
    """Unperturbed energy: (1/2) sum n(n-1) + v sum_<ij> (n_i-1)(n_j-1)."""
    e = ZERO
    for n in st:
        if n > 1:
            e += F(n * (n - 1), 2)
    if v:
        e += v * sum((st[i] - 1) * (st[j] - 1) for i, j in bonds)
    return e


def gs_series(L, bonds, order, v=0):
    """Series [E_0, ..., E_order] of the Mott ground-state energy at v."""
    v = F(v)
    bonds = [(min(i, j), max(i, j)) for i, j in bonds]
    ref = tuple([1] * L)
    psi = [{ref: F(1)}]
    E = [ZERO]

    for k in range(1, order + 1):
        acc = hop(bonds, psi[k - 1])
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
            d = -e0(bonds, st, v)
            if d == 0:
                raise ZeroDivisionError(
                    "degenerate denominator for state %r at v=%s" % (st, v))
            nxt[st] = amp / d
        psi.append(nxt)
    return E
