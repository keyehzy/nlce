# nlce

A linked-cluster (series expansion) library, and two studies built on top of it.

    src/nlce/                  the library: clusters, expansion, series analysis
    studies/triangular/        the frustrated triangular Bose-Hubbard model
    studies/kitaev/            Kitaev's honeycomb at strong J_z -> the toric code

The split is the point. The library knows about lattices, clusters, graph
classes and cumulants, and nothing about any Hamiltonian, order parameter or
lattice in particular. A study supplies the physics as plug-ins and owns its
own data and command.

The two studies use different parts of it, which is the other half of the
point. The triangular one is the full linked-cluster pipeline: many clusters,
cumulants, an assembly onto the lattice. The Kitaev one never touches
`nlce/expansion` at all -- it is a single degenerate cluster handed to the
series engine, and it needed no change to the engine to run.

## Install

FLINT is a build requirement: the perturbation-theory kernel is a compiled
extension, and nothing in the library computes the ground-state series without
it.

    brew install flint            # or: apt install libflint-dev
    pip install -e ".[dev]"

Set `FLINT_DIR` if it lives somewhere pkg-config will not find.

Three commands land on your path:

    nlce       # the library: cluster bookkeeping
    tri-bh     # a study: run, report and plot the triangular model
    kitaev-tc  # a study: the strong-J_z effective Hamiltonian and its checks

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

### The series engine

Per-cluster perturbation theory is where a run spends its time, and in exact
rational arithmetic it is unaffordable: the coefficients reach hundreds of bits
by order 14 and every state amplitude carries them. `nlce/core/_kernel.cpp`
solves the recursion modulo a sequence of word-sized primes and lifts the result
back to Q by CRT and rational reconstruction -- around 100x faster, for the
identical Fractions.

It knows no physics, in keeping with the rest of the library. A model hands it

| | |
|---|---|
| a state space | `L` sites of local dimension `d`, the conserved charges cutting a sector out of them, and a fermionic grading |
| a diagonal | rational couplings times integer-valued operators |
| perturbations | `V_0 .. V_{K-1}`, the expansion running in `g_0 .. g_{K-1}` |
| a model space | `m` vectors, and the energy `E_D` they are degenerate at |

and gets back the block series `h[i][j][key]`. That covers the three shapes an
expansion needs: `m = 1, K = 1` is a ground-state energy series, `m > 1` is a
degenerate Bloch effective Hamiltonian, and `K > 1` gives expectation values and
susceptibilities by Hellmann-Feynman.

`Problem.expectations` is the same physics by a cheaper route when there are
many operators to measure: it contracts a stored left and right eigenvector
series against each one, rather than re-expanding per operator. A table over
site pairs -- `S(q)`, say -- has `L(L-1)/2` of them, so the difference is the
observable being affordable or not.

Operators are **data**, not callbacks -- a callback per matrix element would
give back everything the modular arithmetic wins. Each term is a support, a
table over the support configuration, and a parity mask:

    element = table[config] * (-1)^(parity of the local states under the mask)

That factorization is exact for any product of fermionic operators, where the
mask is the Jordan-Wigner string, and the mask is zero for bosons and spins. So
the three differ only in the mask and the local dimension.

What a digit *means* is three separate tables, because they vary
independently: the additive charges it carries, its fermionic parity, and
nothing else. A charge is an integer table `q(site, digit)` with a conserved
total, optionally modulo `M`, and fixing them is what makes the sector rank
into a dense contiguous range -- which is what lets a flat array replace a hash
map. So `(N_up, N_down)` puts spinful Hubbard on `d = 4` *physical* sites
rather than `2L` unrelated orbitals, particle number plus dipole moment reaches
fractonic models, and a `Z_2` label holds a pairing Hamiltonian in one parity
sector. The grading is separate because the local ordering that makes the
charges natural need not make parity the digit modulo two -- it does for
`|0>, |up>, |up down>, |down>`, and no ordering of the three t-J states can.

A dense index of this kind wants a few global charges; one constraint per site
would explode it, and the engine says so rather than trying.

`tests/test_operators.py` checks the fermionic case against explicit
anticommutation, including two fermion modes packed into one site;
`tests/test_kernel.py` runs bosons, spins, spinless and spinful fermions,
dipole conservation and a parity sector against `tests/reference_series.py`,
the same recursion in exact rationals.

The extension is built at install time and there is no fallback. See
`nlce/core/kernel.py` for the API and `nlce_triangular/pt.py` for a worked
model. `NLCE_KERNEL_CSR_GB` (default 4) caps the stored hop graph, above which
the solve regenerates it per prime instead. `bench/README.md` has the
measurements the design came from.

## The studies

**Triangular Bose-Hubbard**, the full linked-cluster pipeline. See
[studies/triangular/README.md](studies/triangular/README.md). In short:

    tri-bh run gap --kind site --size 10
    tri-bh report summary --kind site --size 10
    tri-bh figures --kind bond --size 8

**Kitaev's honeycomb at strong J_z**, one degenerate cluster carried to high
order. See [studies/kitaev/README.md](studies/kitaev/README.md). The engine is
handed spins, a diagonal and two perturbations as local tables of integers, and
told nothing about fluxes, anyons or toric codes; what comes back at fourth
order is Kitaev's

    -(J_x^2 J_y^2 / 16 |J_z|^3) sum_p Q_p

which is the toric-code Hamiltonian. It is the `m > 1` shape of the engine --
a degenerate Bloch effective Hamiltonian rather than an energy series -- and
the whole study runs in a few seconds, so nothing is stored.

    kitaev-tc heff plaquette
    kitaev-tc flux plaquette
    kitaev-tc check plaquette
    kitaev-tc report

## Tests

    pytest              # ~11 s, library and both studies
    pytest -m slow      # adds the full order-8 enumerations

Library tests use a toy observable and toy models, so what they check is the
library's own bookkeeping and the engine's arithmetic rather than any
particular physics. The physics is tested in the studies: the triangular one
against Elstner & Monien's published coefficients, an exact Hellmann-Feynman
identity and bond/site cross-agreement; the Kitaev one against Kitaev's
coefficient, against the projection of the model's exact conserved flux, and
against dense diagonalisation of the same patch.

## License

MIT -- see [LICENSE](LICENSE).
