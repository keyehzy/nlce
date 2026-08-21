"""Run the per-class perturbation theory, in parallel, resumably.

Every observable needs the same thing here: take the class keys the geometry
found, skip the ones already on disk, compute the rest across a process pool,
and flush to a pickle often enough that a job killed by a walltime limit loses
minutes rather than the whole run.  Only the per-class kernel differs, so that
is the only thing a caller supplies.

Kernels are named by dotted path ("module:function") rather than passed as
objects, so that a worker started with the `spawn` method -- which re-imports
rather than inheriting memory -- resolves the same function the parent meant.
The path is always resolved in the parent before any pool is created: a Pool
whose initializer raises respawns the worker and retries indefinitely, so an
unimportable kernel must be caught before it can hang the run.
"""

import importlib
import time

from nlce.expansion import cache

_JOB = {}
_RESOLVED = {}


def _resolve(path):
    """Import and return the kernel named by 'module:function'."""
    fn = _RESOLVED.get(path)
    if fn is None:
        mod, _, name = path.partition(":")
        fn = getattr(importlib.import_module(mod), name)
        _RESOLVED[path] = fn
    return fn


def _init_worker(kernel, order, v):
    _JOB.update(kernel=kernel, order=order, v=v)
    _resolve(kernel)          # fail loudly in the worker, not per task


def _work(key):
    return key, _resolve(_JOB["kernel"])(key, _JOB["order"], _JOB["v"])


def compute_classes(kernel, keys, order, v, cachefile, nproc=None,
                    verbose=True, chunksize=1, report_every=20, t0=None):
    """{key: series} for every key in `keys`, computing only what is missing.

    `kernel` is a "module:function" path to a callable (key, order, v) -> value.
    Results accumulate in `cachefile`, so re-running an interrupted sweep picks
    up where it stopped.
    """
    t0 = t0 if t0 is not None else time.time()
    raw = cache.load_pickle(cachefile, {})
    todo = [k for k in keys if k not in raw]
    if not todo:
        return raw
    # largest clusters first: they dominate the runtime, and starting them
    # early stops one straggler from holding the pool open at the end
    todo.sort(key=lambda k: (-keys[k], k))

    if verbose:
        print("[%6.1fs] PT for %d classes (v=%s), %d already cached"
              % (time.time() - t0, len(todo), v, len(raw)), flush=True)
    if nproc is None:
        nproc = cache.default_nproc()
    every = cache.checkpoint_every()

    done = 0
    for key, val in _imap(kernel, todo, order, v, nproc, chunksize):
        raw[key] = val
        done += 1
        if done % every == 0:
            cache.atomic_dump(raw, cachefile)
        if verbose and done % report_every == 0:
            print("[%6.1fs]   %d/%d" % (time.time() - t0, done, len(todo)),
                  flush=True)
    cache.atomic_dump(raw, cachefile)
    if verbose:
        print("[%6.1fs] PT done" % (time.time() - t0), flush=True)
    return raw


def _imap(kernel, todo, order, v, nproc, chunksize):
    """Yield (key, value), in a pool when that is worth the startup cost."""
    # Resolve in the parent first.  A Pool whose initializer raises does not
    # fail: it respawns the worker and retries, forever, so a mistyped or
    # unimportable kernel would hang the run instead of reporting itself.
    fn = _resolve(kernel)
    if nproc <= 1:
        for key in todo:
            yield key, fn(key, order, v)
        return
    import multiprocessing as mp
    with mp.Pool(nproc, initializer=_init_worker,
                 initargs=(kernel, order, v)) as pool:
        for item in pool.imap_unordered(_work, todo, chunksize=chunksize):
            yield item
