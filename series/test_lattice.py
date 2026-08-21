"""Regression test for the packed/streaming cluster enumeration.

The packed encoding and `iter_clusters` must reproduce the original
frozenset-based enumeration exactly -- same canonical representatives, same
classes, same multiplicities, hence the same series.  Checks that need a
cached geometry from a previous run are skipped when it is absent, so this is
safe to run in a fresh checkout.

    python3 test_lattice.py
"""

import os
import pickle
import sys
import tempfile

import chi
import lce
from lattice import (CHAIN, SQUARE, TRIANGULAR, canon, canon_packed,
                     enumerate_clusters, iter_clusters, pack, unpack)

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(name, cond, detail=""):
    global ok
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", name,
                           "" if cond else "  " + detail))
    ok = ok and cond


def skip(name, why):
    print("  [skip] %s (%s)" % (name, why))


print("1. pack/unpack roundtrip and canon == canon_packed")
for lat, N in ((TRIANGULAR, 6), (SQUARE, 6), (CHAIN, 6)):
    same = rt = True
    for n, packed in iter_clusters(lat, N):
        for pc in packed:
            bl = unpack(pc)
            rt = rt and pack(bl) == pc
            fs, _ = canon(lat, bl)
            same = same and frozenset(bl) == fs and canon_packed(lat, bl) == pc
    check("%s: pack/unpack roundtrip" % lat.name, rt)
    check("%s: canonical representative matches canon()" % lat.name, same)

print("2. cluster counts (triangular)")
counts = [len(p) for _, p in iter_clusters(TRIANGULAR, 8)]
check("counts to 8", counts == [1, 3, 12, 60, 375, 2613, 19074, 143660],
      "got %s" % counts)

print("3. enumerate_clusters wrapper still yields frozensets")
reps = enumerate_clusters(TRIANGULAR, 5)
check("shape and type",
      [len(r) for r in reps[1:]] == [1, 3, 12, 60, 375]
      and all(isinstance(c, frozenset) for c in reps[5]))

print("4. geometry against a previously cached build")
ref_cache = os.path.join(HERE, "cache")
tmp = tempfile.mkdtemp()
for order in (6, 7, 8):
    gref = os.path.join(ref_cache, "geom_triangular_o%d.pkl" % order)
    if not os.path.exists(gref):
        skip("geometry o%d" % order, "no cached reference")
        continue
    lce.CACHE = tmp
    new = lce.geometry(order, TRIANGULAR, verbose=False)
    with open(gref, "rb") as f:
        old = pickle.load(f)
    check("geometry o%d (classes, multE, accp)" % order,
          all(new[k] == old[k] for k in ("classes", "multE", "accp")))

print("5. chi geometry against a previously cached build")
for order in (6, 8):
    gref = os.path.join(ref_cache, "geomchi_triangular_o%d.pkl" % order)
    if not os.path.exists(gref):
        skip("chi geometry o%d" % order, "no cached reference")
        continue
    chi.CACHE = tmp
    new = chi.geometry_chi(order, TRIANGULAR, verbose=False)
    with open(gref, "rb") as f:
        old = pickle.load(f)
    check("chi geometry o%d (mult, nbonds)" % order,
          all(new[k] == old[k] for k in ("mult", "nbonds")))

print("\n%s" % ("ALL OK" if ok else "*** FAILURES ***"))
sys.exit(0 if ok else 1)
