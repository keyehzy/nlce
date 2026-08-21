# PT kernel benchmark: exact rationals vs multimodular

Measures what the proposed C++/FLINT route buys for the per-cluster
perturbation theory, and what an order-14 run would actually cost.  Only
`gs_series` is reimplemented -- the Mott ground-state Rayleigh-Schroedinger
recursion of `nlce/core/pt.py` -- across four arithmetics over one shared basis
and hop graph, so the numbers differ in arithmetic and in nothing else.

    python -m bench.validate                     # every backend vs gs_series
    python -m bench.run --points 9:10 11:12      # the comparison table
    python -m bench.classes --kind site --size 11
    ./bench/pt_bench --sites 15 --key 15b22 --order 14 --rank --basis-only

Build:

    c++ -O3 -std=c++17 bench/pt_bench.cpp -o bench/pt_bench \
        $(pkg-config --cflags --libs flint)

Machine: Apple M-series, 10 cores, 17 GB, FLINT 3.6.0, single-threaded
throughout.  Clusters are the densest connected site clusters of the
triangular lattice (`bench/clusters.py`, checked against the extremal bound
`3s - ceil(sqrt(12s-3))` and against full enumeration up to 10 sites).

## Correctness

Ten (size, order, V/U) cases, both V/U = 0 and V/U != 0, both index schemes:
`py-fraction`, `py-gmpy2`, `cpp-fmpq`, `cpp-multi` all reproduce
`nlce.core.pt.gs_series` exactly.  No bad primes were encountered in any run.

## The four-way comparison

Solve time in seconds at V/U = 1/4; `setup` is basis BFS plus CSR build.

| sites | order | states | hop entries | setup | py-frac | py-gmpy2 | fmpq | nmod x1 | multi (primes) |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 8 | 1 710 | 22 140 | 0.00 | 0.125 | 0.024 | 0.012 | 0.000 | 0.001 (5) |
| 9 | 10 | 23 728 | 404 084 | 0.03 | 3.083 | 0.716 | 0.561 | 0.003 | 0.020 (7) |
| 9 | 12 | 24 205 | 410 680 | 0.03 | 5.320 | 1.557 | 1.374 | 0.004 | 0.047 (11) |
| 11 | 10 | 313 592 | 6 973 164 | 0.48 | 43.631 | 10.655 | 7.990 | 0.034 | 0.267 (8) |
| 11 | 12 | 339 405 | 7 510 720 | 0.54 | 81.788 | 26.571 | 23.294 | 0.056 | 0.619 (11) |

Multimodular against each baseline: **113-163x** vs the current
`fractions.Fraction` code, **24-43x** vs the same algorithm on `gmpy2.mpq`,
**12-38x** vs C++ with FLINT `fmpq`.  The ratios grow with both size and order.

Three things fall out of the split:

* **Python is not the problem; rational arithmetic is.**  `gmpy2.mpq` is only
  1.3-4x slower than compiled `fmpq` at these sizes.  Porting the recursion to
  C++ while keeping exact rationals buys a factor of a few.  Nearly the whole
  speedup comes from replacing rationals with word-sized modular arithmetic,
  which is the part of the proposal that matters.
* **The prime count is set by the order, not the cluster.**  Order 14 needed
  16 primes of 61 bits at 9, 11 and 13 sites alike.
* **CRT and reconstruction are free.**  At 13 sites and order 14 they together
  take under 3 ms against a 19.6 s solve -- under 0.02%.  Reconstructing every
  cluster class costs essentially nothing, so the "conservative" migration
  (reconstruct per class, keep the existing cumulants and assembly) gives up
  almost nothing in time.  Pushing the modular boundary out through cumulants
  and assembly is worth doing for *cache storage*, not for speed.

## The setup became the bottleneck

Once the solve is modular, building the basis and the hop graph dominates it.
At 12 sites and order 12 the `unordered_map` version spent **63.0 s** on setup
against **0.29 s** per prime -- 200x.

That cost is incidental, not fundamental.  Occupations of N bosons on L sites
are compositions of N into L parts, so a state can be *ranked* into
`[0, C(N+L-1, L-1))` and a flat `uint32` array replaces the hash map:

| 12 sites, order 12 | basis | CSR | one prime |
|---|---|---|---|
| hash map | 20.2 s | 42.8 s | 0.29 s |
| rank index | 1.19 s | 1.34 s | 0.23 s |

**25x on setup**, identical results.  Any C++ port should rank rather than
hash; it is ~30 lines and it is worth more than the CSR layout is.

## What order 14 actually costs

Order 14 with site clusters means clusters of 15 sites (`reliable_order =
size - 1`).  Measured at 15 sites, order 14, V/U = 1/4:

| bonds | basis states | psi vectors | CSR | basis build | CSR build | one prime |
|---|---|---|---|---|---|---|
| 14 (tree) | 17 892 984 | 0.45 GB | 2.34 GB | 8.7 s | 12.5 s | 1.39 s |
| 18 | 27 336 220 | 0.74 GB | 4.49 GB | 19.5 s | 27.4 s | 4.22 s |
| 22 (mean) | 39 422 144 | 1.19 GB | 7.73 GB | 32.8 s | - | - |
| 26 | 51 086 276 | 1.75 GB | 11.56 GB | 53.1 s | - | - |
| 31 (densest) | 68 058 964 | 2.72 GB | 17.90 GB | 82.4 s | - | - |

The basis saturates toward the full Hilbert space: 68.1M of the 77.6M states of
15 bosons on 15 sites are reachable in 14 hops.  There is no sparsity left to
exploit and no cheap majority -- even a 15-site *tree* has 17.9M states.

Two consequences:

* **The CSR does not fit.**  17.9 GB for the densest class, 7.7 GB at the mean
  bond count (22.1, sampled over random connected 15-site clusters).  The hop
  graph has to be regenerated from the packed state on the fly -- cheap, since
  ranking is O(L) integer arithmetic -- which also removes the CSR build from
  setup, at maybe 2-4x on the per-prime hop loop.  Matrix-free brings the
  working set to roughly `psi + slot + states` ~ 1.8 GB at the mean.
* **Build the basis once per class, then sweep the primes.**  At 15 sites and
  18 bonds, setup is 47 s against 4.2 s per prime; 16 primes cost 67 s.  Making
  `(class, prime)` the scheduling unit would roughly double the work.  The
  proposal's ordering -- basis once, primes batched against it -- is confirmed
  by the numbers, not just by taste.

### Whole-run estimate

Graph classes, which are the unit of work, grow about 3.1x per site and the
ratio is still creeping up:

| sites | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|
| classes (cumulative) | 248 | 705 | 2 129 | 6 634 | ~21k | ~68k | ~225k | ~750k |

(measured through 11 sites, extrapolated at x3.1-3.3 beyond).  So an order-14
site run is roughly 525k classes at 15 sites plus ~225k below.  At the mean
bond count, one class is ~80 s of setup plus 16 primes at ~9 s, call it
~230 s with the CSR resident and ~2-4x that matrix-free:

| arithmetic | per class | full order-14 run |
|---|---|---|
| current Python + Fraction | ~9 hours | ~500 000 CPU-days |
| C++ + fmpq | ~2 hours | ~100 000 CPU-days |
| C++ + multimodular (CSR) | ~4 min | ~1 400 CPU-days |
| C++ + multimodular (matrix-free) | ~10-15 min | ~4 000-8 000 CPU-days |

These carry the uncertainty of a 3-4x extrapolation in class count and a 2x in
per-class time, so treat them as one significant figure.

## Verdict

The route is viable, and it is the only one of the three that is.  Exact
rational arithmetic -- in Python or in C++ -- puts order 14 five orders of
magnitude out of reach; multimodular arithmetic puts it at a few thousand
CPU-days, which is a real but ordinary HPC campaign.  The speedup is not a
convenience, it is the whole difference.

Three amendments to the plan as written:

1. **Rank states, do not hash them.**  Setup dominates the modular solve by
   200x otherwise, and 25x of that is recoverable for ~30 lines.
2. **Go matrix-free rather than CSR.**  The CSR is the right *shape* -- the
   traversal really is `row -> dst, coef` -- but at 15 sites it is 8-18 GB per
   class.  Regenerate it from the packed state; ranking makes the destination
   lookup arithmetic.
3. **Do not expect much from pushing modular arithmetic through the cumulants
   and assembly.**  CRT plus reconstruction is under 0.02% of the solve.  That
   redesign is worth doing to shrink the PT caches, not to save time; the
   conservative first stage keeps essentially all of the win.

The one thing the benchmark does *not* settle is geometry.  Enumerating and
classifying 15-site clusters is a separate problem from the PT kernel, and at
~750k classes the Python enumeration (140 s to reach 683k clusters at 12 sites,
growing ~5x per site) will need attention of its own before the kernel speed
matters.

## Files

    clusters.py   benchmark clusters: densest by beam search, validated
    clusters.json the clusters themselves, plus 15-site samples by bond count
    basis.py      reachable-basis growth, the part no backend can change
    classes.py    graph classes per size -- the number of PT solves in a run
    pybench.py    the recursion in Python over Fraction or gmpy2.mpq
    pt_bench.cpp  the recursion in C++ over fmpq, nmod, and multimodular
    validate.py   every backend against nlce.core.pt.gs_series
    run.py        the comparison table
