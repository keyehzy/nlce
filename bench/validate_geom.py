"""Check the C++ geometry against nlce.expansion.geometry._build.

Compares the three things the build produces and the PT stage consumes: how
many clusters each level holds, how many graph classes they fall into, and the
pair table -- entry count and summed weight per canonical displacement.  The
weights are compared as exact rationals, so a disagreement in either the
canonical labelling or the orbit bookkeeping shows up here rather than as a
wrong series much later.
"""

import subprocess
import sys
from collections import defaultdict
from fractions import Fraction

from nlce.core.lattice import TRIANGULAR, disp_orbit_size
from nlce.expansion.classify import PLAIN
from nlce.expansion.clusters import KINDS
from nlce.expansion.geometry import _build

BIN = "bench/geom_bench"


def cpp(size, entrywise=False):
    cmd = [BIN, "--size", str(size),
           "--dump-entries" if entrywise else "--dump"]
    out = subprocess.run(cmd, capture_output=True, text=True,
                         check=True).stdout
    levels, disps, entrytab = [], {}, {}
    classes = entries = None
    for line in out.splitlines():
        f = line.split()
        if line.strip().startswith("sites "):
            levels.append((int(f[1]), int(f[3]), int(f[5])))
        elif line.startswith("CHECK"):
            classes, entries = int(f[2]), int(f[4])
        elif line.startswith("DISP"):
            disps[(int(f[1]), int(f[2]))] = (int(f[3]), int(f[4]))
        elif line.startswith("E "):
            cd = (int(f[1]), int(f[2]))
            cert = (int(f[3]), int(f[4]), int(f[5]))
            entrytab[(cd, cert, int(f[6]), int(f[7]))] = Fraction(int(f[8]))
    return levels, classes, entries, disps, entrytab


def cert_bits(cert):
    """The Python certificate as (n, low word, high word)."""
    n, bits = cert
    lo = sum(1 << k for k, b in enumerate(bits) if b and k < 64)
    hi = sum(1 << (k - 64) for k, b in enumerate(bits) if b and k >= 64)
    return (n, lo, hi)


def python_side(size):
    geo = _build(KINDS["site"], size, TRIANGULAR, PLAIN, True, False)
    entrytab = {}
    disps = {}
    for cd, dd in geo["accp"].items():
        den = disp_orbit_size(TRIANGULAR, cd)
        total = sum(dd.values()) * den
        assert total == int(total), "non-integral numerator sum at %r" % (cd,)
        disps[cd] = (len(dd), int(total))
        for (key, a, b), fac in dd.items():
            entrytab[(cd, cert_bits(key), a, b)] = fac * den
    entries = sum(len(dd) for dd in geo["accp"].values())
    return geo, len(geo["keys"]), entries, disps, entrytab


def main():
    sizes = [int(x) for x in sys.argv[1:]] or [8, 9, 10]
    bad = 0
    for size in sizes:
        # the entry-by-entry comparison is the decisive one -- per-displacement
        # totals survive a wrong vertex labelling, individual entries do not --
        # so run it wherever the table is small enough to hold twice
        entrywise = size <= 10
        levels, c_classes, c_entries, c_disps, c_tab = cpp(size, entrywise)
        geo, p_classes, p_entries, p_disps, p_tab = python_side(size)

        problems = []
        if c_classes != p_classes:
            problems.append("classes %d vs %d" % (c_classes, p_classes))
        if c_entries != p_entries:
            problems.append("accp entries %d vs %d" % (c_entries, p_entries))
        if set(c_disps) != set(p_disps):
            problems.append("displacement sets differ (%d vs %d)"
                            % (len(c_disps), len(p_disps)))
        else:
            for cd in sorted(p_disps):
                if c_disps[cd] != p_disps[cd]:
                    problems.append("displacement %r: %r vs %r"
                                    % (cd, c_disps[cd], p_disps[cd]))
        if entrywise:
            if c_tab != p_tab:
                only_c = len(set(c_tab) - set(p_tab))
                only_p = len(set(p_tab) - set(c_tab))
                wrong = sum(1 for k in set(c_tab) & set(p_tab)
                            if c_tab[k] != p_tab[k])
                problems.append("entries: %d only in C++, %d only in Python, "
                                "%d differing weights" % (only_c, only_p, wrong))
        for s, nclu, ncls in levels:
            if geo["counts"][s - 1] != nclu:
                problems.append("level %d clusters %d vs %d"
                                % (s, nclu, geo["counts"][s - 1]))

        print("size %-3d classes %-7d accp %-9d %-11s %s"
              % (size, p_classes, p_entries,
                 "entrywise" if entrywise else "checksums",
                 "ok" if not problems else "FAIL: " + "; ".join(problems[:3])),
              flush=True)
        bad += bool(problems)

    print("\n%d/%d sizes agree with geometry._build" % (len(sizes) - bad,
                                                        len(sizes)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
