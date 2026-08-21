"""Validate the PT engine against the explicit results in Elstner & Monien's
appendix (open Bose-Hubbard chains, n_0 = 1).

Elstner's table uses  x_E = t/U  with H_hop = -t*sum(...).  Our convention is
H_hop = +x*sum(...), so ours = theirs with x_E -> -x for the odd orders.
"""
from fractions import Fraction as F
from pt import Cluster


def chain(nbonds, v=0):
    L = nbonds + 1
    return Cluster(L, [(i, i + 1) for i in range(nbonds)], v=v)


def show(name, series):
    print(name, [str(c) for c in series])


ok = True


def check(name, got, want):
    global ok
    good = list(got)[:len(want)] == list(want)
    ok = ok and good
    print(("  OK  " if good else " FAIL "), name)
    if not good:
        print("      got :", [str(c) for c in list(got)[:len(want)]])
        print("      want:", [str(c) for c in want])


print("=== cluster Mott ground-state energies (even in x, sign-independent) ===")
# 1 bond: -4x^2 + 16x^4 - 128x^6 ; 2 bonds: -8x^2+20x^4+40/3 x^6
# 3 bonds: -12x^2 + 24x^4 + 392/9 x^6
check("chain 1 bond E_Mott",
      chain(1).gs_series(6),
      [F(0), F(0), F(-4), F(0), F(16), F(0), F(-128)])
check("chain 2 bonds E_Mott",
      chain(2).gs_series(6),
      [F(0), F(0), F(-8), F(0), F(20), F(0), F(40, 3)])
check("chain 3 bonds E_Mott",
      chain(3).gs_series(6),
      [F(0), F(0), F(-12), F(0), F(24), F(0), F(392, 9)])

print()
print("=== one-particle effective Hamiltonians (Elstner appendix) ===")
for nb, want in [
    (1, {(0, 0): [F(1), F(0), F(5, 2)],
         (0, 1): [F(0), F(2), F(0), F(-3, 2)],
         (1, 0): [F(0), F(2), F(0), F(-3, 2)]}),
    (2, {(0, 0): [F(1), F(0), F(5, 2), F(0)],
         (0, 1): [F(0), F(2), F(0), F(-21, 2)],
         (0, 2): [F(0), F(0), F(-2), F(0)],
         (1, 0): [F(0), F(2), F(0), F(0)],
         (1, 1): [F(1), F(0), F(5), F(0)],
         (1, 2): [F(0), F(2), F(0), F(0)],
         (2, 0): [F(0), F(0), F(-2), F(0)],
         (2, 1): [F(0), F(2), F(0), F(-21, 2)],
         (2, 2): [F(1), F(0), F(5, 2), F(0)]}),
    (3, {(0, 3): [F(0), F(0), F(0), F(6)],
         (1, 2): [F(0), F(2), F(0), F(-9)],
         (1, 1): [F(1), F(0), F(5), F(0)]}),
]:
    h = chain(nb).heff_series(3, +1)
    for (u, w), want_s in want.items():
        n = len(want_s)
        # the appendix H_eff table is written for +t hopping, i.e. our x
        got = [h[u][w][k] for k in range(n)]
        check("chain %d bonds  H(%d,%d)" % (nb, u + 1, w + 1), got, want_s)

print()
print("=== one-hole effective Hamiltonian, 1 bond (analytic check) ===")
hh = chain(1).heff_series(3, -1)
# holon hop amplitude is  n_0 * x = x  (transformed matrix element n_i = 1)
show("H_hole(0,0)", hh[0][0])
show("H_hole(0,1)", hh[0][1])

print()
print("ALL OK" if ok else "FAILURES PRESENT")
