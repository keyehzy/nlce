"""Driver: chiral susceptibility from *site* clusters, for a set of V/U.

The site-cluster counterpart of run_chi.py.  An s-site cluster contributes
from x^(s-2), so chi_c is exact through x^(s-2) -- at every V/U, which the
bond expansion's x^(nb-2) is not.
"""
import pickle
import sys
import time
from fractions import Fraction as F

import nlce_chi


def main():
    nsites = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vs = [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)]
    if len(sys.argv) > 2:
        vs = [F(s) for s in sys.argv[2].split(",")]
    rel = nlce_chi.reliable_order(nsites)
    nlce_chi.geometry_chi_sites(nsites, verbose=True)
    for v in vs:
        t0 = time.time()
        r = nlce_chi.run_chi(nsites, v=v, verbose=True)
        fn = "chi_site_tri_s%d_v%s.pkl" % (nsites,
                                           str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(r, f)
        print("v=%s chi_c/N = %s" % (v, [str(c) for c in r["chi"]]), flush=True)
        print("v=%s reliable to x^%d, %.1fs -> %s"
              % (v, rel, time.time() - t0, fn), flush=True)


if __name__ == "__main__":
    main()
