# Kitaev's honeycomb at strong J_z, and the toric code it flows to

    H = -J_x sum_{x-links} sx_j sx_k
        -J_y sum_{y-links} sy_j sy_k
        -J_z sum_{z-links} sz_j sz_k

For |J_z| >> |J_x|, |J_y| the z-links lock into dimers, and the 2^n locked
configurations of n dimers are degenerate. Kitaev's treatment of that limit
finds that first and third order vanish, that second order is only a constant,
and that the first state-dependent operator appears at fourth order as

    -(J_x^2 J_y^2 / 16 |J_z|^3) sum_p Q_p

with Q_p a four-spin operator on the square lattice the dimers contract to --
the toric code. This study gets that out of the series engine from local
tables of integers, and nothing else.

    nlce_kitaev/    the honeycomb, the model, the Pauli transform, the report
    tests/          the physics tests

Nothing is stored and nothing is cached: the whole study is a few seconds of
work, so every command recomputes.

## Running

    kitaev-tc patches                  # the patches and their geometry
    kitaev-tc heff plaquette           # H_eff order by order
    kitaev-tc heff stack --order 6 --pauli
    kitaev-tc flux plaquette           # the exact fluxes and their projections
    kitaev-tc check plaquette          # against dense diagonalisation
    kitaev-tc scan                     # the |J_z|^3 in Kitaev's coefficient
    kitaev-tc report                   # all of it, into RESULTS.md

The last one writes `RESULTS.md`, which is not tracked: like the triangular
study's, it is regenerated rather than stored, and a number in it that has gone
stale is a number that no longer holds.

## What the engine is told

A `Space` of L two-state sites in one Z_2 sector, a diagonal `-J_z sum sz sz`
as a rational coupling times an integer-valued operator, and two perturbations
`-sum sx sx` and `-sum sy sy` as integer tables over pairs of sites. The model
space is the 2^n locked dimer configurations, which makes this the `m > 1`
shape of `nlce.core.kernel` -- a degenerate Bloch effective Hamiltonian rather
than a ground-state energy, and the shape the triangular study only uses for
one-quasiparticle sectors.

Nothing in that input mentions a flux, a plaquette, an anyon or a toric code.
The word "hexagon" does not reach the engine; faces exist in `lattice.py` to
decide which links a patch has and are never handed over.

J_x and J_y are kept as separate expansion parameters, so a block of the series
is the exact rational coefficient of `J_x^a J_y^b`. That is what makes the
fourth-order statement readable at all: order four is not one number but five,
and four of them are zero.

## What comes back

    J_x^2 J_y^2   -1/16 * Q0

on a one-face patch, with `Q0 = ZYYZ` on the four effective spins around the
face, and `-1/16 * Q0 - 1/16 * Q1` on a two-face patch. Odd orders are empty,
second order is a multiple of the identity, and the coefficient tracks
`-1/(16 |J_z|^3)` through every rational J_z tried, positive or negative.

## Reading the operator off the matrix

The engine returns a 2^n by 2^n matrix per order, which is not an answer.
`pauli.py` resolves it in the basis of Pauli strings -- exactly, in rationals
-- and `flux.py` supplies the names: it builds Kitaev's conserved hexagon
operator W_p, checks `[W_p, H] = 0` as Pauli algebra rather than as matrices,
and projects it onto the manifold. That projection is a single Pauli string
with coefficient one, and it is the same string perturbation theory produces.

So the study says the same thing twice by routes that share no code. The
symmetry argument gives the *operator*: W_p commutes with H, therefore with
H_eff, and its projection is Q_p. The expansion gives the *coefficient*. That
they agree on the operator is the check that neither is an artefact.

Every order is then tested for membership in the algebra the fluxes generate,
and nothing has ever fallen outside it -- including at sixth order, where a
`Q0 * Q1` term appears on a two-face patch. A product of fluxes, never a new
operator.

## Patches, and what is a lattice statement

| patch | faces | sites | effective spins | note |
|---|---|---|---|---|
| `plaquette` | 1 | 8 | 4 | the smallest patch containing a whole hexagon |
| `stack` | 2 | 12 | 6 | faces stacked, sharing two effective spins |
| `row` | 2 | 14 | 7 | faces side by side, sharing one |

A patch is a set of faces plus whatever sites complete every z-dimer, which is
why one face needs eight sites and not six: a dangling half-dimer would leave
a site whose energy does not lock, and the manifold would not be the one the
limit is about.

**The fourth-order coefficient is the lattice's.** A fourth-order process on
this manifold has to traverse a closed hexagon, and a hexagon that fits in a
patch has all four of its non-z links there, so no patch can be missing any of
it. All three patches give exactly -1/16 per face.

**The constants are not, and neither is anything above fourth order.** They
count links, and a finite patch is missing some; a sixth-order process is free
to wander off the edge. `plaquette` and `stack` disagree about `J_x^2 J_y^4`
and agree exactly about `J_x^2 J_y^2`, which is the distinction made visible.
Numbers past order four are reported as the patch's own.

## Against the model itself

Exact rational arithmetic guards against a mis-summed recursion, not against
the model being the wrong one: a sign error, a link on the wrong axis, or a
model space that is not the degenerate manifold would each give a perfectly
consistent series for some other Hamiltonian. So the patch is also built as a
plain matrix of floats and diagonalised. Truncated at order n, the deviation
from the low 2^n levels falls by `2^(n+2)` per halving of lambda -- n+2 rather
than n+1, since the odd orders vanish -- and the tests pin that exponent at
orders two, four and six rather than any single number agreeing.

Dense diagonalisation is refused above twelve sites, so `row` is checked by
everything except that.

The engine itself is checked against `tests/reference_series.py`, the library's
pure-rational recursion, on this model: spins in a Z_2 sector with a sixteen-
state model space, which is not a shape the library's own tests cover.

## Where this differs from the triangular study

That one is a linked-cluster expansion: many clusters, cumulants, an assembly
onto the lattice. This one is a single degenerate cluster carried to high
order, and there is no lattice sum anywhere. What they share is the engine,
which is the point -- `nlce/expansion` is not involved here at all, and
`nlce/core/kernel` did not need a line changed to take a model it had never
seen.
