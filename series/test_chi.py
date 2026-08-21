"""End-to-end validation of the susceptibility (g^2) machinery.

If the perturbing operator is taken to be the kinetic operator T itself
(symmetric weights (1,1) on every bond) then trivially

        E(x, g) = E(x + g)

so the coefficient of g^2 x^m in the per-site energy must equal
C(m+2,2) * e_{m+2}, where e_n are the coefficients of the *already validated*
ground-state energy series E_Mott/N.  This exercises exactly the same code
path as the chiral susceptibility: multi-parameter Rayleigh-Schroedinger PT,
sub-cluster subtraction of the g^2 weights, and the embedding sums.

As for chi, an n-bond cluster contributes to the g^2 part already at order
x^(n-2), so with clusters up to nb bonds the check is valid up to x^(nb-2).
"""
from fractions import Fraction as F

import lce
from graphs import edges_from_cert, graph_key
from lattice import TRIANGULAR, connected, sites_of
from pt import Cluster

NB = 6


def main():
    geo = lce.geometry(NB, TRIANGULAR, verbose=False)
    classes, multE = geo["classes"], geo["multE"]

    raw = {}
    for cert in classes:
        nv, edges = edges_from_cert(cert)
        cl = Cluster(nv, edges, v=F(0))
        extras = [[(1, 1)] * len(edges)]
        raw[cert] = cl.gs_series_multi(NB, extras, maxdeg=2)[(2,)]

    weights = {}
    for cert in sorted(classes, key=lambda c: (classes[c], c)):
        nv, edges = edges_from_cert(cert)
        W = list(raw[cert])
        n = len(edges)
        for mask in range(1, (1 << n) - 1):
            sub = [edges[i] for i in range(n) if mask >> i & 1]
            if not connected(sub):
                continue
            cert2, _ = graph_key(sorted(sites_of(sub)), sub)
            for k in range(NB + 1):
                W[k] -= weights[cert2][k]
        weights[cert] = W

    c2 = [F(0)] * (NB + 1)
    for cert, m in multE.items():
        for k in range(NB + 1):
            if weights[cert][k]:
                c2[k] += m * weights[cert][k]

    res = lce.run(NB, v=0, verbose=False)
    e = res["EN"]
    ok = True
    print("  m   c2[m] (g^2 machinery)      C(m+2,2)*e_{m+2}        match")
    for m in range(NB - 1):
        want = F((m + 2) * (m + 1), 2) * e[m + 2]
        good = c2[m] == want
        ok = ok and good
        print("  %-3d %-26s %-24s %s" % (m, c2[m], want, "OK" if good else "FAIL"))
    print()
    print("g^2 machinery validated up to x^%d:" % (NB - 2), ok)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
