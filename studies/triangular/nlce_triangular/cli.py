"""Command line for the triangular Bose-Hubbard study.

    tri-bh run gap --kind site --size 10        # the sweep over V/U
    tri-bh run chi --kind bond --size 8 --v 0,1/4
    tri-bh geometry gap --kind site --size 11   # build the cache, once
    tri-bh report summary --kind site --size 10
    tri-bh figures --kind bond --size 8
    tri-bh ls

Generic cluster bookkeeping that is not about this model -- enumerating the
clusters of a lattice, say -- lives in the library's own `nlce` command.

This replaces the eight run_*.py drivers, which differed only in which module
they called and what they named the output, and the chain*.sh scripts, which
sequenced them by polling the filesystem for output files.  To sequence runs,
put several `nlce run` commands in a shell script: each one exits when it is
done, so `&&` is enough.
"""

import argparse
import os
import sys
import time
from fractions import Fraction as F

from nlce import results
from nlce.core.lattice import TRIANGULAR
from nlce.expansion import engine
from nlce.expansion.clusters import KINDS
from nlce_triangular.observables import OBSERVABLES

#: the V/U sweep every driver used to hardcode
DEFAULT_VS = "0,1/20,1/10,3/20,1/5,1/4"

#: the study is about one lattice; the spelling is accepted either way
LATTICES = {"tri": TRIANGULAR, "triangular": TRIANGULAR}

#: what to echo after a run, per observable
_HEADLINE = {"gap": None, "chi": "chi", "m0": "m0", "sq": None}


def _vlist(text):
    return [F(s.strip()) for s in text.split(",") if s.strip()]


def _common(p, size_default=8):
    p.add_argument("--kind", choices=sorted(KINDS), default="bond",
                   help="expand over bond or site clusters (default: bond)")
    p.add_argument("--size", type=int, default=size_default,
                   help="bond count (bond clusters) or site count (site "
                        "clusters); default %d" % size_default)
    p.add_argument("--lattice", choices=sorted(LATTICES), default="tri")
    p.add_argument("--results-dir", default=None,
                   help="where finished runs live (default ./data, or "
                        "$NLCE_RESULTS)")


def cmd_run(a):
    obs = OBSERVABLES[a.observable]
    kind, lat = KINDS[a.kind], LATTICES[a.lattice]
    vs = _vlist(a.v)
    # build the geometry once up front rather than racing for it per V/U
    engine.build_geometry(obs, kind, a.size, lat, verbose=not a.quiet)
    for v in vs:
        t0 = time.time()
        res = engine.run(obs, kind, a.size, v=v, lat=lat, order=a.order,
                         nproc=a.nproc, verbose=not a.quiet)
        path = results.save(res, a.results_dir)
        key = _HEADLINE[obs.name]
        if key:
            print("v=%s %s = %s"
                  % (v, key, [str(c) for c in res[key]]), flush=True)
        print("v=%s exact through x^%d, %.1fs -> %s"
              % (v, res["exact_order"], time.time() - t0,
                 os.path.basename(path)), flush=True)


def cmd_geometry(a):
    obs = OBSERVABLES[a.observable]
    engine.build_geometry(obs, KINDS[a.kind], a.size, LATTICES[a.lattice],
                          verbose=True)
    print("geometry ready for %s, %s clusters, size %d"
          % (a.observable, a.kind, a.size))


def cmd_report(a):
    from nlce_triangular.reports import chiral, gap, neutral, summary
    common = dict(kind=a.kind, size=a.size, lattice=LATTICES[a.lattice].name,
                  dirname=a.results_dir, lat=LATTICES[a.lattice])
    if a.which == "gap":
        gap.main(**common)
    elif a.which == "chiral":
        chiral.main(**common)
    elif a.which == "neutral":
        neutral.main(**common)
    else:
        text = summary.main(chi_size=a.chi_size, outdir=a.outdir, **common)
        path = os.path.join(a.outdir, "RESULTS.md")
        os.makedirs(a.outdir, exist_ok=True)
        with open(path, "w") as f:
            f.write(text + "\n")
        print("\nwrote %s and %s"
              % (path, os.path.join(a.outdir, "results.json")), flush=True)


def cmd_figures(a):
    from nlce_triangular.reports import figures
    common = dict(kind=a.kind, size=a.size, chi_size=a.chi_size,
                  lattice=LATTICES[a.lattice].name, dirname=a.results_dir,
                  lat=LATTICES[a.lattice], outdir=a.outdir)
    if a.which in ("series", "all"):
        figures.series_figure(**common)
    if a.which in ("neutral", "all"):
        figures.neutral_figure(**common)


def cmd_migrate(a):
    from nlce_triangular.migrate import migrate_dir
    written = migrate_dir(a.source, a.results_dir)
    print("migrated %d results into %s"
          % (len(written), results.results_dir(a.results_dir)))


def cmd_ls(a):
    import glob
    import pickle
    found = sorted(glob.glob(os.path.join(results.results_dir(a.results_dir),
                                          "*.pkl")))
    if not found:
        print("no results stored")
        return
    for fn in found:
        with open(fn, "rb") as f:
            r = pickle.load(f)
        print("%-44s  %s" % (os.path.basename(fn), results.describe(r)))


def build_parser():
    p = argparse.ArgumentParser(
        prog="tri-bh", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="compute an observable over a V/U sweep")
    r.add_argument("observable", choices=sorted(OBSERVABLES))
    _common(r)
    r.add_argument("--v", default=DEFAULT_VS,
                   help="comma-separated rational V/U values (default: %s)"
                        % DEFAULT_VS)
    r.add_argument("--order", type=int, default=None,
                   help="how far to carry the per-cluster PT (default: as far "
                        "as the cluster size justifies)")
    r.add_argument("--nproc", type=int, default=None)
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=cmd_run)

    g = sub.add_parser("geometry", help="build and cache the geometry only")
    g.add_argument("observable", choices=sorted(OBSERVABLES))
    _common(g)
    g.set_defaults(func=cmd_geometry)

    rep = sub.add_parser("report", help="tables from stored runs")
    rep.add_argument("which", choices=("gap", "chiral", "neutral", "summary"))
    _common(rep)
    rep.add_argument("--chi-size", type=int, default=None,
                     help="cluster size of the chiral runs, if it differs")
    rep.add_argument("--outdir", default=".")
    rep.set_defaults(func=cmd_report)

    f = sub.add_parser("figures", help="figures from stored runs")
    f.add_argument("which", nargs="?", choices=("series", "neutral", "all"),
                   default="all")
    _common(f)
    f.add_argument("--chi-size", type=int, default=None)
    f.add_argument("--outdir", default=".")
    f.set_defaults(func=cmd_figures)

    m = sub.add_parser("migrate", help="import pre-refactor result pickles")
    m.add_argument("source", help="directory holding the old *.pkl results")
    m.add_argument("--results-dir", default=None)
    m.set_defaults(func=cmd_migrate)

    l = sub.add_parser("ls", help="list stored runs")
    l.add_argument("--results-dir", default=None)
    l.set_defaults(func=cmd_ls)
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
        # piping into `head` closes stdout early; that is not an error
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
