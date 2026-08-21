# nlce

A linked-cluster (series expansion) library, and a study of the frustrated
triangular Bose-Hubbard model built on top of it.

    src/nlce/                  the library: clusters, expansion, series analysis
    studies/triangular/        one worked study: observables, results, reports

The split is the point. The library knows about lattices, clusters, graph
classes and cumulants, and nothing about any Hamiltonian, order parameter or
lattice in particular. A study supplies the physics as plug-ins and owns its
own data and command.

## Install

    pip install -e ".[dev]"

Two commands land on your path:

    nlce      # the library: cluster bookkeeping
    tri-bh    # the study: run, report and plot the triangular model

## The library

The whole expansion is one pipeline, in `nlce/expansion/engine.py`:

    geometry -> per-class perturbation theory -> cumulants -> lattice assembly

Three things vary, and each is an object rather than a copy of the pipeline:

| axis | where | what it decides |
|------|-------|-----------------|
| `ClusterKind` | `expansion/clusters.py` | bond or site clusters: what the enumeration yields and what a subcluster is |
| `Classifier` | `expansion/classify.py` | when two clusters are the same class -- bare graph, or graph plus a sign pattern |
| `Observable` | supplied by a study | the per-cluster kernel, the value shape, and the lattice assembly rule |

Writing a new observable means writing a kernel and an `assemble`; writing a
new *model* means writing a cluster solver. Neither requires touching the
pipeline. Sign-decorated classes are parameterised by the sign rule, so the
library never learns what pattern a given lattice cares about.

    nlce enumerate tri 9              # class counts per order, bond clusters
    nlce enumerate tri 11 --kind site
    nlce cache-path

Environment: `NLCE_CACHE` (geometry and per-class PT caches, default
`./cache`), `NLCE_RESULTS` (finished runs, default `./data`),
`NLCE_CHECKPOINT_EVERY`, `NLCE_REQUIRE_GEOMETRY`. The older `LCE_*` spellings
are still honoured.

### The optional PT kernel

The Mott ground-state series is exact rational arithmetic, and past about
eleven sites that is what the run costs: the coefficients reach hundreds of
bits and every state amplitude carries them. `nlce/core/ptkernel/` is the same
recursion in C++, solved modulo a sequence of word-sized primes and lifted back
to Q by CRT and rational reconstruction -- roughly 150x faster at eleven sites,
returning the identical Fractions.

    nlce build-kernel     # needs FLINT and a C++ compiler
    nlce kernel-info

It is not built at install time and nothing requires it: `Cluster.gs_series`
uses it when it is there and runs the Python recursion when it is not. Set
`NLCE_PT_BACKEND=cpp` to make a missing kernel an error instead -- a long run
that quietly took the slow path is worse than one that refuses to start --
or `python` to ignore it. `NLCE_PT_CSR_GB` (default 4) caps the stored hop
graph, above which the solve regenerates it per prime instead.

Clusters of more than 15 sites, or with a truncated `nmax`, fall back to
Python: occupations are packed four bits per site, which at unit filling is
exactly the limit the packing allows. `bench/README.md` has the measurements
the design came from.

## The study

See [studies/triangular/README.md](studies/triangular/README.md). In short:

    tri-bh run gap --kind site --size 10
    tri-bh report summary --kind site --size 10
    tri-bh figures --kind bond --size 8

## Tests

    pytest              # ~18 s, library and study
    pytest -m slow      # adds the full order-8 enumerations

Library tests use a toy observable, so what they check is the library's own
bookkeeping rather than some model's perturbation theory. The physics is
tested in the study, against Elstner & Monien's published coefficients, an
exact Hellmann-Feynman identity, and bond/site cross-agreement.

## License

MIT -- see [LICENSE](LICENSE).
