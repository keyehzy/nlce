"""Run the four-way PT benchmark and print the comparison table.

    python -m bench.run --points 9:10 11:10 --v 1/4

Each point is `sites:order`.  Backends that would not finish in a useful time
at a given point are skipped rather than estimated; a skipped cell prints "-".
The table separates basis construction from the solve, because they scale
differently and the modular backends make the first one dominant.
"""

import argparse
import re
import subprocess
import sys
import time
from fractions import Fraction

from bench.pybench import gs_profile, load_cluster, rational_type

BIN = "bench/pt_bench"


def run_cpp(sites, order, v, backend, index="rank"):
    cmd = [BIN, "--sites", str(sites), "--order", str(order), "--v", v,
           "--backend", backend]
    if index == "rank":
        cmd.append("--rank")
    out = subprocess.run(cmd, capture_output=True, text=True,
                         check=True).stdout
    r = {}
    m = re.search(r"basis (\d+) states, (\d+) hop entries\s+"
                  r"\[basis ([\d.]+)s, csr ([\d.]+)s\]", out)
    if m:
        r["states"] = int(m.group(1))
        r["entries"] = int(m.group(2))
        r["setup"] = float(m.group(3)) + float(m.group(4))
    for tag in ("fmpq", "nmod", "multi"):
        m = re.search(r"\[%s\][^\n]*total ([\d.]+)s" % tag, out)
        if m:
            r[tag] = float(m.group(1))
    m = re.search(r"\[multi\] (\d+) primes \((\d+) bad\)", out)
    if m:
        r["primes"] = int(m.group(1))
        r["bad"] = int(m.group(2))
    return r


def run_py(sites, order, v, kind):
    nv, edges = load_cluster(sites)
    t = time.perf_counter()
    _, _, p = gs_profile(nv, edges, order, Fraction(v), rational_type(kind))
    return {"total": p["total"], "setup": p["setup"],
            "wall": time.perf_counter() - t}


def fmt(x):
    if x is None:
        return "%9s" % "-"
    return "%9.3f" % x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", nargs="+", default=["7:8", "9:10", "11:10"])
    ap.add_argument("--v", default="1/4")
    ap.add_argument("--py-limit", type=int, default=400_000,
                    help="skip the Python backends above this basis size")
    ap.add_argument("--fmpq-limit", type=int, default=1_500_000,
                    help="skip the fmpq backend above this basis size")
    ap.add_argument("--index", default="rank", choices=["rank", "hash"],
                    help="how the basis is indexed during setup")
    a = ap.parse_args()

    rows = []
    for pt in a.points:
        sites, order = (int(x) for x in pt.split(":"))
        print("running s=%d order=%d ..." % (sites, order), file=sys.stderr,
              flush=True)

        probe = run_cpp(sites, order, a.v, "nmod", a.index)
        n = probe["states"]

        r = {"sites": sites, "order": order, "states": n,
             "entries": probe["entries"], "setup": probe["setup"],
             "nmod": probe["nmod"]}

        m = run_cpp(sites, order, a.v, "multi", a.index)
        r["multi"] = m["multi"]
        r["primes"] = m["primes"]

        if n <= a.fmpq_limit:
            r["fmpq"] = run_cpp(sites, order, a.v, "fmpq", a.index)["fmpq"]
        if n <= a.py_limit:
            r["py_fraction"] = run_py(sites, order, a.v, "fraction")["total"]
            r["py_gmpy2"] = run_py(sites, order, a.v, "gmpy2")["total"]
        rows.append(r)

    print("\nsolve time, seconds (v=%s); setup = basis BFS + CSR build [%s index]\n"
          % (a.v, a.index))
    print("%-6s %-6s %10s %12s %8s | %9s %9s %9s %9s %9s"
          % ("sites", "order", "states", "hop entries", "setup",
             "py-frac", "py-gmpy2", "fmpq", "nmod x1", "multi"))
    print("-" * 118)
    for r in rows:
        print("%-6d %-6d %10d %12d %8.2f | %s %s %s %s %s  (%d primes)"
              % (r["sites"], r["order"], r["states"], r["entries"], r["setup"],
                 fmt(r.get("py_fraction")), fmt(r.get("py_gmpy2")),
                 fmt(r.get("fmpq")), fmt(r["nmod"]), fmt(r["multi"]),
                 r["primes"]))

    print("\nspeedup of the multimodular solve")
    for r in rows:
        base = r.get("py_fraction")
        if base:
            print("  s=%d order=%d:  %.0fx vs py-fraction, %.0fx vs py-gmpy2, "
                  "%.0fx vs fmpq"
                  % (r["sites"], r["order"], base / r["multi"],
                     r["py_gmpy2"] / r["multi"], r["fmpq"] / r["multi"]))
        elif r.get("fmpq"):
            print("  s=%d order=%d:  %.0fx vs fmpq"
                  % (r["sites"], r["order"], r["fmpq"] / r["multi"]))


if __name__ == "__main__":
    main()
