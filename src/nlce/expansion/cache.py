"""On-disk caches, atomic writes and worker-count policy.

These used to live in `lce.py`, which made the energy expansion an import
dependency of every other observable.  Nothing here knows any physics.

Environment
-----------
NLCE_CACHE             where the (large) geometry and PT caches live, so a
                       batch system can put them on scratch instead of next to
                       the source.  Default: ./cache
NLCE_CHECKPOINT_EVERY  flush the PT cache every this many completed classes.
NLCE_REQUIRE_GEOMETRY  set to 1 to refuse to *build* a missing geometry.
The former LCE_* spellings are still honoured.
"""

import os
import pickle

_DEFAULT_CACHE = os.path.join(os.getcwd(), "cache")


def _env(name, default=None):
    """Read NLCE_<name>, falling back to the historical LCE_<name>."""
    return os.environ.get("NLCE_" + name, os.environ.get("LCE_" + name, default))


def cache_dir():
    """Directory for geometry and per-class PT caches, created on demand.

    Read through a function rather than frozen into a module constant so that
    tests and the CLI can redirect it after import.
    """
    d = _env("CACHE") or _DEFAULT_CACHE
    os.makedirs(d, exist_ok=True)
    return d


def cache_path(*parts):
    return os.path.join(cache_dir(), *parts)


def checkpoint_every():
    """Completed classes between PT-cache flushes.

    A job killed by a walltime limit then loses minutes rather than the whole
    run.
    """
    return int(_env("CHECKPOINT_EVERY", "50"))


def require_cached_geometry():
    """Whether a missing geometry is an error rather than something to build.

    Array jobs set this so that a missing geometry fails one task immediately
    instead of having every task rebuild the same thing concurrently and race
    on the write.
    """
    return _env("REQUIRE_GEOMETRY") == "1"


def default_nproc():
    """Worker count: the Slurm allocation if there is one, else the machine.

    `os.cpu_count()` reports every physical core regardless of how many the
    scheduler actually granted, so on a shared node it silently oversubscribes.
    """
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        val = os.environ.get(var)
        if val and val.isdigit() and int(val) > 0:
            return max(1, int(val) - 1)
    return max(1, (os.cpu_count() or 2) - 1)


def atomic_dump(obj, path):
    """Pickle to `path` via a temporary file + rename.

    A plain dump that is interrupted half-way leaves a truncated pickle, which
    on restart is indistinguishable from a corrupt cache and costs the entire
    run.  os.replace is atomic on POSIX.
    """
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def load_pickle(path, default=None):
    """Contents of `path`, or `default` if it does not exist."""
    if not os.path.exists(path):
        return default
    with open(path, "rb") as f:
        return pickle.load(f)


def vtag(v):
    """Filename-safe form of a rational V/U, e.g. F(3,20) -> '3over20'."""
    return str(v).replace("/", "over")


def cached(path, build, verbose=True, label="cache"):
    """Return the pickle at `path`, else `build()` it and store it atomically.

    Honours NLCE_REQUIRE_GEOMETRY: when set, a miss raises instead of building.
    """
    got = load_pickle(path)
    if got is not None:
        return got
    if require_cached_geometry():
        raise RuntimeError(
            "%s %s is missing and NLCE_REQUIRE_GEOMETRY is set; build it in a "
            "single job first (nlce geometry ...)" % (label, path))
    obj = build()
    atomic_dump(obj, path)
    return obj
