"""Convert results written by the pre-refactor scripts to the current format.

The old drivers each invented their own filename and payload
(res_tri_o8_v1over20.pkl, chi_tri_nb8_v0.pkl, sq_site_tri_s10_v1over4.pkl,
...).  This reads them, tags each with the metadata the flat files only
implied, and stores them under the single scheme in `nlce.results`, so that
finished compute survives the rename.

Both reach figures are recomputed rather than copied: the old files carry only
the nominal one, and some omit it entirely.
"""

import os
import pickle
import re
from fractions import Fraction as F

from nlce import results
from nlce.expansion.clusters import KINDS
from nlce_triangular.observables import OBSERVABLES

#: old basename -> (observable, cluster kind, payload keys)
_PATTERNS = (
    (re.compile(r"^res_site_tri_s(\d+)_v(.+)\.pkl$"), "gap", "site"),
    (re.compile(r"^res_tri_o(\d+)_v(.+)\.pkl$"), "gap", "bond"),
    (re.compile(r"^chi_site_tri_s(\d+)_v(.+)\.pkl$"), "chi", "site"),
    (re.compile(r"^chi_tri_nb(\d+)_v(.+)\.pkl$"), "chi", "bond"),
    (re.compile(r"^m0_site_tri_s(\d+)_v(.+)\.pkl$"), "m0", "site"),
    (re.compile(r"^m0_tri_nb(\d+)_v(.+)\.pkl$"), "m0", "bond"),
    (re.compile(r"^sq_site_tri_s(\d+)_v(.+)\.pkl$"), "sq", "site"),
    (re.compile(r"^sq_tri_o(\d+)_v(.+)\.pkl$"), "sq", "bond"),
)

_PAYLOAD = {"gap": ("EN", "Hp", "Hh"), "chi": ("chi",), "m0": ("m0",),
            "sq": ("S",)}


def classify(basename):
    """(observable, kind, size) for an old result filename, or None."""
    for rx, obs, kind in _PATTERNS:
        m = rx.match(basename)
        if m:
            return obs, kind, int(m.group(1))
    return None


def migrate_file(path, dirname=None):
    """Rewrite one old result into the current format; return the new path."""
    what = classify(os.path.basename(path))
    if what is None:
        return None
    obs, kind, size = what
    with open(path, "rb") as f:
        old = pickle.load(f)
    v = F(old["v"])
    res = {"observable": obs, "kind": kind, "lattice": old.get("lattice",
                                                               "triangular"),
           "size": size, "order": old["order"], "v": v,
           "reliable_order": OBSERVABLES[obs].reliable_order(KINDS[kind],
                                                             size),
           "exact_order": OBSERVABLES[obs].exact_order(KINDS[kind], size, v)}
    for k in _PAYLOAD[obs]:
        res[k] = old[k]
    return results.save(res, dirname)


def migrate_dir(src, dirname=None, verbose=True):
    """Migrate every recognised result in `src`.  Returns the paths written."""
    written = []
    for name in sorted(os.listdir(src)):
        if not name.endswith(".pkl"):
            continue
        out = migrate_file(os.path.join(src, name), dirname)
        if out is None:
            if verbose:
                print("  skip     %s" % name)
            continue
        written.append(out)
        if verbose:
            print("  migrated %s -> %s" % (name, os.path.basename(out)))
    return written
