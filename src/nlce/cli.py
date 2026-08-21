"""Command line for the library itself.

Only operations that are about clusters and lattices rather than about any
particular model:

    nlce enumerate tri 9              # class counts per order, bond clusters
    nlce enumerate tri 11 --kind site
    nlce cache-path                   # where caches are being written
    nlce build-kernel                 # compile the C++ PT kernel
    nlce kernel-info                  # whether it is built, and where

Studies bring their own command for running and reporting their observables;
see `tri-bh` in studies/triangular.
"""

import argparse
import os
import sys
import time

from nlce.core import ptfast
from nlce.core.lattice import CHAIN, SQUARE, TRIANGULAR
from nlce.expansion import cache
from nlce.expansion.clusters import KINDS

LATTICES = {"tri": TRIANGULAR, "triangular": TRIANGULAR,
            "sq": SQUARE, "square": SQUARE, "chain": CHAIN}


def cmd_enumerate(a):
    lat, kind = LATTICES[a.lattice], KINDS[a.kind]
    t0 = time.time()
    total = 0
    for n, clusters in kind.stream(lat, a.size):
        total += len(clusters)
        nsites = max((len(s) for s, _, _ in clusters), default=0)
        print("%s=%2d  reps=%8d  cumulative=%9d  max sites=%d  [%.1fs]"
              % (kind.size_word[:5], n, len(clusters), total, nsites,
                 time.time() - t0), flush=True)
    print("time %.1fs" % (time.time() - t0))


def cmd_cache_path(a):
    print(cache.cache_dir())


def cmd_build_kernel(a):
    path = ptfast.build(dest=a.output, verbose=a.verbose)
    print("built %s" % path)
    ptfast.reset()
    print(ptfast.info())


def cmd_kernel_info(a):
    print(ptfast.info())


def build_parser():
    p = argparse.ArgumentParser(
        prog="nlce", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enumerate", help="count cluster classes per size")
    e.add_argument("lattice", choices=sorted(LATTICES))
    e.add_argument("size", type=int)
    e.add_argument("--kind", choices=sorted(KINDS), default="bond")
    e.set_defaults(func=cmd_enumerate)

    c = sub.add_parser("cache-path", help="show the active cache directory")
    c.set_defaults(func=cmd_cache_path)

    b = sub.add_parser("build-kernel", help="compile the C++ PT kernel")
    b.add_argument("--output", help="where to write the library")
    b.add_argument("--verbose", action="store_true", help="show the compiler")
    b.set_defaults(func=cmd_build_kernel)

    k = sub.add_parser("kernel-info", help="report the PT kernel state")
    k.set_defaults(func=cmd_kernel_info)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
        # flush inside the guard: output is buffered, so a closed pipe
        # otherwise surfaces as an unraisable error during interpreter shutdown
        sys.stdout.flush()
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
