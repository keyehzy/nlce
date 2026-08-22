"""Build the perturbation-theory kernel.

Metadata lives in pyproject.toml; this file exists because the kernel is a
compiled extension and needs FLINT's include and library paths discovered on
the machine doing the build.  The extension is not optional -- `Cluster` has no
Python fallback for the ground-state series -- so a missing FLINT is a build
failure with a message saying what to install, rather than a working install
that turns out to be a hundred times slower.

    macOS     brew install flint
    Debian    apt install libflint-dev
    conda     conda install -c conda-forge libflint

Set FLINT_DIR if it is somewhere else; CFLAGS/LDFLAGS are honoured as usual.
"""

import os
import subprocess
import sys

from setuptools import Extension, setup


def pkg_config(*args):
    try:
        out = subprocess.run(["pkg-config"] + list(args), capture_output=True,
                             text=True, check=True)
        return out.stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None


def flint_paths():
    """(include_dirs, library_dirs) for FLINT, from pkg-config or the usual places."""
    root = os.environ.get("FLINT_DIR")
    if root:
        inc = os.path.join(root, "include")
        if not os.path.exists(os.path.join(inc, "flint", "flint.h")):
            sys.stderr.write("\nnlce: FLINT_DIR=%s has no include/flint/flint.h;"
                             " the build will fail.\n\n" % root)
        return [inc], [os.path.join(root, "lib")]

    cflags = pkg_config("--cflags", "flint")
    libs = pkg_config("--libs", "flint")
    if cflags is not None and libs is not None:
        return ([f[2:] for f in cflags if f.startswith("-I")],
                [f[2:] for f in libs if f.startswith("-L")])

    # pkg-config is not everywhere, and a conda or homebrew prefix is not on the
    # default search path; look before failing the build over a missing tool
    prefixes = [sys.prefix, "/opt/homebrew", "/usr/local", "/usr"]
    inc, lib = [], []
    for p in prefixes:
        if os.path.exists(os.path.join(p, "include", "flint", "flint.h")):
            inc.append(os.path.join(p, "include"))
            lib.append(os.path.join(p, "lib"))
    if not inc:
        sys.stderr.write(
            "\nnlce: FLINT not found.  The PT kernel is a required extension;\n"
            "install FLINT (brew install flint / apt install libflint-dev /\n"
            "conda install -c conda-forge libflint) or set FLINT_DIR.\n\n")
    return inc, lib


include_dirs, library_dirs = flint_paths()

setup(
    ext_modules=[
        Extension(
            "nlce.core.%s" % name,
            sources=["src/nlce/core/%s.cpp" % name],
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            runtime_library_dirs=library_dirs if sys.platform != "win32" else [],
            libraries=["flint"],
            extra_compile_args=["-O3", "-std=c++17"],
        )
        for name in ("_kernel",)
    ],
)
