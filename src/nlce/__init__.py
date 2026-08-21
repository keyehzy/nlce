"""Series expansions for the extended Bose-Hubbard model on 2D lattices.

Layers, bottom up:

  core/        physics and combinatorics with no I/O -- exact rational
               perturbation theory (`pt`), cluster enumeration and canonical
               forms (`lattice`), graph certificates (`graphs`).
  expansion/   the shared linked-cluster machinery: geometry construction,
               the checkpointed parallel PT driver, and cumulant subtraction.
  observables/ what to measure -- each supplies a per-cluster PT kernel and a
               lattice assembly rule, and inherits the pipeline from
               `expansion.engine`.
  analysis/    series analysis (Pade, dlog-Pade, Euler transform) and critical
               point estimation.  Floating point; everything above is exact.
  reports/     tables and figures built from stored runs.
"""

__version__ = "1.0.0"
