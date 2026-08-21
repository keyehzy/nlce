"""How many graph classes a run of each size has to solve.

The kernel benchmark answers what one cluster class costs.  What a whole run
costs is that number times this one, so an order-14 target needs both.  Classes
-- not lattice clusters -- are the unit of work, since the PT is memoised on
the graph certificate.
"""

import argparse
import time

from nlce.core.lattice import TRIANGULAR
from nlce.expansion.classify import PLAIN
from nlce.expansion.clusters import KINDS


def counts(kind, size, lat=TRIANGULAR, classifier=PLAIN, verbose=True):
    """[(level, clusters_at_level, cumulative_classes)] up to `size`."""
    keys = {}
    rows = []
    t0 = time.time()
    for level, clusters in kind.stream(lat, size):
        for sts, bonds, orbit in clusters:
            key, _ = classifier.key(sts, bonds)
            keys.setdefault(key, level)
        rows.append((level, len(clusters), len(keys)))
        if verbose:
            print("  %s %-3d  clusters %10d  classes (cumulative) %10d  [%.1fs]"
                  % (kind.size_word, level, len(clusters), len(keys),
                     time.time() - t0), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", default="site", choices=sorted(KINDS))
    ap.add_argument("--size", type=int, default=11)
    a = ap.parse_args()
    print("%s clusters up to %d" % (a.kind, a.size))
    rows = counts(KINDS[a.kind], a.size)

    print("\ngrowth in classes per level:")
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1][2], rows[i][2]
        if prev:
            print("  %d -> %d:  x%.2f" % (rows[i - 1][0], rows[i][0], cur / prev))


if __name__ == "__main__":
    main()
