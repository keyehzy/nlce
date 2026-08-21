"""Driver: chiral (bond-current) susceptibility series.

NOTE ON ORDER.  For the energy and the one-quasiparticle effective
Hamiltonian a cluster with n bonds first contributes at order x^n.  For the
g^2 (susceptibility) part two of the bond visits are supplied by the current
operator itself, so an n-bond cluster contributes already at order x^(n-2).
Clusters up to n bonds therefore determine chi only up to order x^(n-2).
"""
import pickle
import sys
import time
from fractions import Fraction as F

import chi


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vs = [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)]
    if len(sys.argv) > 2:
        vs = [F(s) for s in sys.argv[2].split(",")]
    chi.geometry_chi(nb, verbose=True)
    for v in vs:
        t0 = time.time()
        r = chi.run_chi(nb, v=v, verbose=True)
        r["reliable_order"] = nb - 2
        fn = "chi_tri_nb%d_v%s.pkl" % (nb, str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(r, f)
        print("v=%s chi_c/N = %s" % (v, [str(c) for c in r["chi"]]), flush=True)
        print("v=%s reliable to x^%d, %.1fs -> %s"
              % (v, nb - 2, time.time() - t0, fn), flush=True)


if __name__ == "__main__":
    main()
