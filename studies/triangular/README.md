# Frustrated triangular Bose-Hubbard model

    H = J sum_<ij> (b+_i b_j + h.c.)  +  (U/2) sum_i n_i(n_i-1)
        + V sum_<ij> (n_i-1)(n_j-1)

at unit filling with **J > 0** -- the frustrated sign. The expansion parameter
is `x = J/U`; `V/U` enters the unperturbed energies only, so for each rational
`V/U` the result is an exact rational power series in `x`.

    nlce_triangular/    observables, current pattern, critical analysis, reports
    data/               73 stored runs (the results this study rests on)
    tests/              the physics tests

## Running

    tri-bh run gap --kind site --size 10        # sweeps V/U, stores results
    tri-bh run chi --kind bond --size 8 --v 0,1/4
    tri-bh report summary --kind site --size 10 # tables -> RESULTS.md
    tri-bh figures --kind bond --size 8
    tri-bh ls                                   # what is stored

Long runs want the geometry built once, up front, so array-job tasks do not
race to build the same thing:

    tri-bh geometry gap --kind site --size 11
    NLCE_REQUIRE_GEOMETRY=1 tri-bh run gap --kind site --size 11

## Observables

| name  | quantity                                                  |
|-------|-----------------------------------------------------------|
| `gap` | Mott energy E/N and the dispersions, hence the charge gap |
| `chi` | static chiral (bond-current) susceptibility chi_c/N       |
| `m0`  | first spectral moment <j^2>/N of the chiral channel       |
| `sq`  | equal-time structure factor S(q)                          |

`chi` and `m0` are built from the K-point current pattern in `current.py`,
which is what makes their cluster classes carry a sign pattern rather than a
bare graph.

## Bond or site clusters

The one choice that matters physically:

* **bond** clusters are the classical choice and are exact to their nominal
  order at `V/U = 0`. Once `V != 0` they are not: V is a bond term of H0, a
  cluster carries it only on its own bonds, and a sub-bond-set need not contain
  every lattice bond between its own sites, so the cumulants stop vanishing
  where the counting assumes they do. Roughly half the coefficients are then
  *wrong*, not merely imprecise.
* **site** clusters carry every induced lattice bond, which restores the
  cancellation, and are exact over their whole length at every `V/U`.

Every stored run records both figures: `reliable_order` (the nominal reach,
which the analyses are fitted to) and `exact_order` (what actually holds at
that `V/U`). Reports print the second beside the first rather than silently
truncating, because at `V/U != 0` what survives is too short to yield a
critical point at all -- and that is itself the finding.

## Migrating older results

Results written by the pre-refactor `run_*.py` drivers are read with

    tri-bh migrate path/to/old/results

which retags them and stores them under the current scheme. Geometry and PT
caches are not migrated; they rebuild on first use.
