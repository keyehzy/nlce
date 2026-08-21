"""Driver: equal-time structure factor S(q) for a set of V/U."""
import pickle
import sys
import time
from fractions import Fraction as F

import sq
from lattice import TRIANGULAR


def main():
    order = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vs = [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)]
    if len(sys.argv) > 2:
        vs = [F(s) for s in sys.argv[2].split(",")]
    for v in vs:
        t0 = time.time()
        r = sq.run_sq(order, v=v, verbose=True)
        fn = "sq_tri_o%d_v%s.pkl" % (order, str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(r, f)
        sK = sq.sq_series(TRIANGULAR, r, (4.1887902047863905, 0.0))
        print("v=%s  S(K) = %s" % (v, [str(c) for c in sK]), flush=True)
        print("v=%s  done in %.1fs -> %s" % (v, time.time() - t0, fn),
              flush=True)


if __name__ == "__main__":
    main()
