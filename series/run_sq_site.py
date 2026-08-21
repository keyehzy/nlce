"""Driver: equal-time structure factor S(q) from *site* clusters.

The site-cluster counterpart of run_sq.py.  Reliable through x^(s-1), the same
as the gap: the Hellmann-Feynman source acts on a site pair rather than a
cluster bond, so it supplies no free link and every site must still be reached
by the hopping.  Unlike the bond expansion that range holds at every V/U.
"""
import pickle
import sys
import time
from fractions import Fraction as F

import nlce_sq
import sq
from lattice import TRIANGULAR


def main():
    nsites = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vs = [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)]
    if len(sys.argv) > 2:
        vs = [F(s) for s in sys.argv[2].split(",")]
    rel = nlce_sq.reliable_order(nsites)
    for v in vs:
        t0 = time.time()
        r = nlce_sq.run_sq(nsites, v=v, verbose=True)
        fn = "sq_site_tri_s%d_v%s.pkl" % (nsites, str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(r, f)
        sK = sq.sq_series(TRIANGULAR, r, (4.1887902047863905, 0.0))
        print("v=%s  S(K) = %s" % (v, [str(c) for c in sK]), flush=True)
        print("v=%s  reliable to x^%d, %.1fs -> %s"
              % (v, rel, time.time() - t0, fn), flush=True)


if __name__ == "__main__":
    main()
