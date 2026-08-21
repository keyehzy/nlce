"""Driver: m0 = <j^2>/N from *site* clusters, for a set of V/U.

The site-cluster counterpart of run_m0.py.  Reliable through x^(s-2), as for
chi_c, and for the same reason; the two share the decorated site geometry.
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
    for v in vs:
        t0 = time.time()
        r = nlce_chi.run_m0(nsites, v=v, verbose=True)
        fn = "m0_site_tri_s%d_v%s.pkl" % (nsites, str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(r, f)
        print("v=%s m0 = %s" % (v, [str(c) for c in r["m0"]]), flush=True)
        print("v=%s reliable to x^%d, %.1fs -> %s"
              % (v, rel, time.time() - t0, fn), flush=True)


if __name__ == "__main__":
    main()
