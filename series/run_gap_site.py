"""Driver: charge-gap series from *site* clusters, for a set of V/U.

The site-cluster counterpart of run_gap.py.  Index is the number of sites, not
the number of bonds, and Delta_K is exact through x^(s-1) at every V/U -- see
series/nlce.py for why the bond expansion is not, once V != 0.
"""
import pickle
import sys
import time
from fractions import Fraction as F

import lce
import nlce
from lattice import TRIANGULAR


def main():
    nsites = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vs = [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)]
    if len(sys.argv) > 2:
        vs = [F(s) for s in sys.argv[2].split(",")]
    rel = nlce.reliable_order(nsites)
    nlce.geometry_sites(nsites, TRIANGULAR, verbose=True)
    for v in vs:
        t0 = time.time()
        res = nlce.run(nsites, v=v, verbose=True)
        fn = "res_site_tri_s%d_v%s.pkl" % (nsites, str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(res, f)
        dK = lce.gap_series(TRIANGULAR, res, lce.KPT)
        print("v=%s  Delta_K = %s" % (v, [str(c) for c in dK]), flush=True)
        print("v=%s  reliable to x^%d, %.1fs -> %s"
              % (v, rel, time.time() - t0, fn), flush=True)


if __name__ == "__main__":
    main()
