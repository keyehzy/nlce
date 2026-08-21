"""The C++ multimodular perturbation-theory kernel, and how to reach it.

`nlce.core.pt` computes the Mott ground-state series in exact rational
arithmetic, which is correct and, past about eleven sites, ruinous: the
coefficients grow to hundreds of bits and every state amplitude carries them.
The kernel in `ptkernel/pt_kernel.cpp` runs the same recursion modulo a
sequence of word-sized primes and lifts the result back to Q, which is two
orders of magnitude faster and returns exactly the same Fractions.

It is opt-in and it never has to be present.  The library is not built at
install time -- it needs FLINT and a C++ compiler, which a plotting-only
install has no reason to have -- so `Cluster.gs_series` uses it when it is
there and falls back to the Python recursion when it is not.  Build it once
with `nlce build-kernel`.

Environment
-----------
NLCE_PT_BACKEND  "auto" (default) to use the kernel when it is available,
                 "python" to ignore it, "cpp" to require it and fail loudly if
                 it is missing -- which is what a long production run wants,
                 rather than silently taking the slow path for a week.
NLCE_PT_LIB      explicit path to the shared library, bypassing the search.
NLCE_PT_CSR_GB   memory the hop graph may occupy before the solve switches to
                 regenerating it per prime instead (default 4).
"""

import ctypes
import os
import subprocess
import sys
import sysconfig
import tempfile
from fractions import Fraction as F

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "ptkernel", "pt_kernel.cpp")

MAX_SITES = 15

_ERRORS = {
    -1: "invalid argument",
    -2: "cluster has more than %d sites" % MAX_SITES,
    -3: "degenerate resolvent denominator",
    -4: "rational reconstruction did not converge",
    -5: "out of memory",
    -6: "site occupation overflowed the 4-bit packing",
}


class KernelError(RuntimeError):
    """The kernel was reached and refused the problem."""


class KernelUnavailable(RuntimeError):
    """The kernel is not built, or cannot be loaded."""


class Degenerate(KernelError, ZeroDivisionError):
    """A resolvent denominator vanishes at this v.

    Also a ZeroDivisionError, which is what the Python recursion raises for the
    same cluster and coupling, so callers need not know which backend ran.
    """


# --------------------------------------------------------------------------
# locating and building the library
# --------------------------------------------------------------------------

def _libname():
    return "libnlce_pt" + (".dylib" if sys.platform == "darwin" else ".so")


def _user_cache_dir():
    """Per-user build directory, independent of the working directory.

    Deliberately not `expansion.cache.cache_dir()`: that one is relative to
    wherever the run was launched, and a binary rebuilt per working directory
    is a footgun rather than a cache.
    """
    base = (os.environ.get("XDG_CACHE_HOME")
            or os.path.join(os.path.expanduser("~"), ".cache"))
    return os.path.join(base, "nlce")


def candidate_paths():
    """Where a built library may live, in search order."""
    explicit = os.environ.get("NLCE_PT_LIB")
    out = [explicit] if explicit else []
    out.append(os.path.join(os.path.dirname(SOURCE), _libname()))
    out.append(os.path.join(_user_cache_dir(), _libname()))
    return out


def library_path():
    """Path of the first library that exists, or None."""
    for p in candidate_paths():
        if p and os.path.exists(p):
            return p
    return None


def _flint_flags():
    try:
        out = subprocess.run(["pkg-config", "--cflags", "--libs", "flint"],
                             capture_output=True, text=True, check=True)
        return out.stdout.split()
    except (OSError, subprocess.CalledProcessError):
        # a plain -lflint still works when FLINT sits in the default prefix
        return ["-lflint"]


def build(dest=None, verbose=False):
    """Compile the kernel and return the path to it.

    Writes through a temporary file and renames, so that concurrent builders
    (several workers of one run, say) cannot see a half-written library.
    """
    if dest is None:
        dest = os.environ.get("NLCE_PT_LIB")
    if dest is None:
        d = _user_cache_dir()
        os.makedirs(d, exist_ok=True)
        dest = os.path.join(d, _libname())
    dest = os.path.abspath(dest)
    cxx = os.environ.get("CXX") or sysconfig.get_config_var("CXX") or "c++"
    fd, tmp = tempfile.mkstemp(prefix=".nlce_pt.", dir=os.path.dirname(dest))
    os.close(fd)
    cmd = cxx.split() + ["-O3", "-std=c++17", "-shared", "-fPIC", SOURCE,
                         "-o", tmp] + _flint_flags()
    if verbose:
        print(" ".join(cmd), flush=True)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise KernelUnavailable(
                "compiling %s failed:\n%s" % (SOURCE, r.stderr.strip()))
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


_LIB = None
_LOAD_ERROR = None


def _load():
    global _LIB, _LOAD_ERROR
    if _LIB is not None or _LOAD_ERROR is not None:
        return _LIB
    path = library_path()
    if path is None:
        _LOAD_ERROR = ("no kernel library found (looked in %s); build it with "
                       "`nlce build-kernel`"
                       % ", ".join(p for p in candidate_paths() if p))
        return None
    try:
        lib = ctypes.CDLL(path)
    except OSError as exc:
        _LOAD_ERROR = "cannot load %s: %s" % (path, exc)
        return None
    lib.nlce_pt_gs_series.restype = ctypes.c_int
    lib.nlce_pt_gs_series.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int64)]
    lib.nlce_pt_free.restype = None
    lib.nlce_pt_free.argtypes = [ctypes.c_void_p]
    lib.nlce_pt_version.restype = ctypes.c_char_p
    lib.nlce_pt_version.argtypes = []
    _LIB = lib
    return _LIB


def reset():
    """Forget a cached load, so that a fresh build is picked up in process."""
    global _LIB, _LOAD_ERROR
    _LIB = None
    _LOAD_ERROR = None


def available():
    """Whether the kernel can be loaded right now."""
    return _load() is not None


def unavailable_reason():
    _load()
    return _LOAD_ERROR


def backend():
    """The configured backend: "auto", "python" or "cpp"."""
    return (os.environ.get("NLCE_PT_BACKEND") or "auto").lower()


def info():
    """Human-readable state of the kernel, for the CLI."""
    lib = _load()
    if lib is None:
        return "pt kernel: unavailable (%s)" % _LOAD_ERROR
    return "pt kernel: %s (abi %s), backend=%s" % (
        library_path(), lib.nlce_pt_version().decode(), backend())


# --------------------------------------------------------------------------
# the call
# --------------------------------------------------------------------------

MODES = {"auto": 0, "csr": 1, "matrix-free": 2}


def gs_series(L, bonds, order, v=0, mode="auto", prime_bits=61,
              max_primes=1024, csr_budget_gb=None, stats=None):
    """Mott ground-state series [E_0..E_order] as exact Fractions.

    `stats`, if a dict, is filled with what the run cost: primes used and
    rejected, basis size, whether the hop graph was stored or regenerated, and
    the setup and solve times in seconds.
    """
    lib = _load()
    if lib is None:
        raise KernelUnavailable(_LOAD_ERROR)
    if L > MAX_SITES:
        raise KernelError(_ERRORS[-2])
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % sorted(MODES))
    v = F(v)
    if csr_budget_gb is None:
        csr_budget_gb = float(os.environ.get("NLCE_PT_CSR_GB", "4"))

    flat = []
    for i, j in bonds:
        flat += [int(i), int(j)]
    arr = (ctypes.c_int32 * max(1, len(flat)))(*flat)
    out = ctypes.c_char_p()
    st = (ctypes.c_int64 * 8)()

    rc = lib.nlce_pt_gs_series(
        int(L), len(bonds), arr, int(order), int(v.numerator),
        int(v.denominator), MODES[mode], int(prime_bits), int(max_primes),
        float(csr_budget_gb), ctypes.byref(out), st)

    if rc != 0:
        if rc == -3:
            raise Degenerate(
                "degenerate denominator for basis state %d at v=%s" % (st[7], v))
        raise KernelError("%s (code %d)" % (_ERRORS.get(rc, "error"), rc))

    try:
        text = out.value.decode()
    finally:
        lib.nlce_pt_free(out)
    E = [F(line) for line in text.split("\n") if line]
    if len(E) != order + 1:
        raise KernelError("kernel returned %d of %d coefficients"
                          % (len(E), order + 1))

    if stats is not None:
        stats.update(primes=st[0], bad_primes=st[1], states=st[2],
                     hops="csr" if st[3] == 1 else "matrix-free",
                     hop_entries=st[4], setup=st[5] / 1e6, solve=st[6] / 1e6)
    return E


def try_gs_series(cluster, order):
    """The fast path for `pt.Cluster.gs_series`, or None to stay in Python.

    Returns None whenever the kernel is unsuitable rather than raising, so that
    the caller keeps a correct answer in every case the Python recursion covers
    -- larger clusters, a truncated nmax, an unbuilt library.  The exception is
    NLCE_PT_BACKEND=cpp, where being silently slow is the worse outcome.
    """
    mode = backend()
    if mode == "python":
        return None
    require = mode == "cpp"
    if cluster.L > MAX_SITES or cluster.nmax < cluster.L or order < 0:
        if require:
            raise KernelError(
                "NLCE_PT_BACKEND=cpp, but this cluster (L=%d, nmax=%s) is "
                "outside the kernel's range: at most %d sites and no truncated "
                "nmax.  Use NLCE_PT_BACKEND=auto to let such clusters fall back"
                " to Python." % (cluster.L, cluster.nmax, MAX_SITES))
        return None
    if not available():
        if require:
            raise KernelUnavailable(_LOAD_ERROR)
        return None
    return gs_series(cluster.L, cluster.bonds, order, cluster.v)
