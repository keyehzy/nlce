"""Driver: charge-gap series of the frustrated triangular Bose-Hubbard model
for a set of nearest-neighbour repulsions V/U."""
import pickle
import sys
import time
from fractions import Fraction as F

import lce
from lattice import TRIANGULAR


def main():
    order = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vs = [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)]
    if len(sys.argv) > 2:
        vs = [F(s) for s in sys.argv[2].split(",")]
    lce.geometry(order, TRIANGULAR, verbose=True)
    for v in vs:
        t0 = time.time()
        res = lce.run(order, v=v, verbose=True)
        fn = "res_tri_o%d_v%s.pkl" % (order, str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(res, f)
        dK = lce.gap_series(TRIANGULAR, res, lce.KPT)
        print("v=%s  Delta_K = %s" % (v, [str(c) for c in dK]), flush=True)
        print("v=%s  done in %.1fs -> %s" % (v, time.time() - t0, fn),
              flush=True)


if __name__ == "__main__":
    main()
