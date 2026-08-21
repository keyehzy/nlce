"""Driver: m0 = <j^2>/N (first spectral moment of the chiral channel)."""
import pickle
import sys
import time
from fractions import Fraction as F

import neutral


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vs = [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)]
    if len(sys.argv) > 2:
        vs = [F(s) for s in sys.argv[2].split(",")]
    for v in vs:
        t0 = time.time()
        r = neutral.run_m0(nb, v=v, verbose=True)
        fn = "m0_tri_nb%d_v%s.pkl" % (nb, str(v).replace("/", "over"))
        with open(fn, "wb") as f:
            pickle.dump(r, f)
        print("v=%s m0 = %s" % (v, [str(c) for c in r["m0"]]), flush=True)
        print("v=%s reliable to x^%d, %.1fs -> %s"
              % (v, nb - 2, time.time() - t0, fn), flush=True)


if __name__ == "__main__":
    main()
