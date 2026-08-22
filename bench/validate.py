"""Cross-check every backend against the library's own gs_series.

The benchmark is only worth reading if all four paths compute the same series,
so this runs the matrix before any timing is quoted.  V/U = 0 and V/U != 0 are
both covered because the coupling enters the resolvent denominators, which is
exactly where the modular backend does something structurally different: it
inverts them once per prime instead of dividing exactly every time.
"""

import subprocess
import sys
from fractions import Fraction

from bench.pybench import gs_profile, load_cluster, rational_type, reference

BIN = "bench/pt_bench"

CASES = [
    (5, 6, "0"), (5, 6, "1/4"),
    (7, 6, "0"), (7, 6, "1/4"), (7, 8, "3/20"),
    (9, 6, "0"), (9, 8, "1/5"), (9, 8, "1/20"),
    (11, 5, "1/4"), (11, 6, "0"),
]


def cpp(sites, order, v, backend, rank=False):
    cmd = [BIN, "--sites", str(sites), "--order", str(order), "--v", v,
           "--backend", backend]
    if rank:
        cmd.append("--rank")
    out = subprocess.run(cmd, capture_output=True, text=True,
                         check=True).stdout
    E = {}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("E["):
            k = int(line[2:line.index("]")])
            E[k] = Fraction(line.split("=", 1)[1].strip())
    return [E[k] for k in sorted(E)]


def main():
    fails = 0
    for sites, order, v in CASES:
        nv, edges = load_cluster(sites)
        ref = reference(nv, edges, order, v)

        got = {"py-fraction": [Fraction(c) for c in gs_profile(
                   nv, edges, order, Fraction(v), rational_type("fraction"))[0]],
               "py-gmpy2": [Fraction(c) for c in gs_profile(
                   nv, edges, order, Fraction(v), rational_type("gmpy2"))[0]],
               "cpp-fmpq": cpp(sites, order, v, "fmpq"),
               "cpp-multi": cpp(sites, order, v, "multi"),
               "cpp-fmpq-rank": cpp(sites, order, v, "fmpq", rank=True),
               "cpp-multi-rank": cpp(sites, order, v, "multi", rank=True)}

        bad = [name for name, E in got.items() if E != list(ref)]
        status = "ok" if not bad else "FAIL " + ",".join(bad)
        print("s=%-3d order=%-3d v=%-6s %s" % (sites, order, v, status),
              flush=True)
        fails += bool(bad)

    print("\n%d/%d cases agree with nlce_triangular.pt.gs_series"
          % (len(CASES) - fails, len(CASES)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
