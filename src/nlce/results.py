"""Where finished runs are stored, and how they are found again.

One naming scheme for every result, so that loading is a lookup rather than a
per-report glob pattern:

    <observable>_<kind>_<lattice>_<sizetag>_v<value>.pkl
    gap_site_triangular_s10_v3over20.pkl

Each file holds the dict returned by `expansion.engine.run`, which carries
enough metadata (observable, kind, lattice, size, order, V/U and the honest
reliable order) to be interpreted on its own.
"""

import glob
import os
import pickle
from fractions import Fraction as F

from nlce.expansion.cache import atomic_dump, vtag

_DEFAULT_DIR = os.path.join(os.getcwd(), "data")


def results_dir(dirname=None):
    """Directory holding finished runs, created on demand."""
    d = dirname or os.environ.get("NLCE_RESULTS") or _DEFAULT_DIR
    os.makedirs(d, exist_ok=True)
    return d


def filename(observable, kind, lattice, size, v):
    letter = "o" if kind == "bond" else "s"
    return "%s_%s_%s_%s%d_v%s.pkl" % (observable, kind, lattice, letter, size,
                                      vtag(F(v)))


def save(res, dirname=None):
    """Store a run and return the path written."""
    path = os.path.join(results_dir(dirname),
                        filename(res["observable"], res["kind"],
                                 res["lattice"], res["size"], res["v"]))
    atomic_dump(res, path)
    return path


def load(observable, kind="bond", size=8, lattice="triangular", dirname=None):
    """Every stored V/U for one (observable, kind, size), sorted by V/U."""
    pat = os.path.join(results_dir(dirname),
                       "%s_%s_%s_%s%d_v*.pkl"
                       % (observable, kind, lattice,
                          "o" if kind == "bond" else "s", size))
    out = []
    for fn in glob.glob(pat):
        with open(fn, "rb") as f:
            out.append(pickle.load(f))
    out.sort(key=lambda r: float(r["v"]))
    return out


def load_by_v(observable, kind="bond", size=8, lattice="triangular",
              dirname=None):
    """The same, keyed by str(V/U) so several observables can be joined."""
    return {str(r["v"]): r
            for r in load(observable, kind, size, lattice, dirname)}


def reliable(res, key=None):
    """The coefficients of `res[key]` the run nominally determines.

    This is the series the analyses are fitted to.  With no `key`, returns the
    count instead.
    """
    n = res["reliable_order"] + 1
    if key is None:
        return n
    return list(res[key])[:n]


def exact(res):
    """How many of those coefficients actually hold at this run's V/U.

    Equal to `reliable` for site clusters and for bond clusters at V/U = 0;
    smaller for a bond run at V/U != 0, where the tail is wrong rather than
    merely imprecise.  Reports quote it beside the fitted series.
    """
    return res.get("exact_order", res["reliable_order"]) + 1


def describe(res):
    """One-line provenance, for report headers."""
    return ("%s from %s clusters, %s=%d, %s, V/U=%s (exact through x^%d)"
            % (res["observable"], res["kind"],
               "order" if res["kind"] == "bond" else "S",
               res["size"], res["lattice"], res["v"],
               res.get("exact_order", res["reliable_order"])))
