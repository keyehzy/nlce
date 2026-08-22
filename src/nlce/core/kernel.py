"""Modular series engine: a graded Rayleigh-Schroedinger solver over Q.

The engine knows no physics.  A model supplies a state space, a diagonal energy
as rational couplings times integer-valued operators, and one or more
perturbations; the engine returns the exact rational block series

    h[i][j][key],   key a multi-index over the perturbation parameters

computed modulo a sequence of word-sized primes and lifted back by CRT and
rational reconstruction.  The three shapes of problem this covers:

    m = 1, K = 1     non-degenerate ground-state energy series
    m > 1, K = 1     degenerate Bloch effective Hamiltonian on m states
    K > 1            multi-parameter series; the g^1 and g^2 coefficients are
                     expectation values and susceptibilities by Hellmann-Feynman

`Problem.expectations` reaches the g^1 numbers a second way, contracting the
left and right eigenvector series against a list of operators.  It gives the
same answers as the K > 1 route and exists because it amortises: one pair of
series serves any number of observables, which is what a table over site pairs
needs.

Operators are data.  A term is a support, a table over the support
configuration, and a parity mask; the matrix element is

    table[config] * (-1)^(parity of the occupations under the mask)

which is exact for any product of fermionic operators -- the mask is the
Jordan-Wigner string -- and has a zero mask for bosons and spins.  Build terms
with `Term.from_map`, which takes the map you would write on paper.

Environment
-----------
NLCE_KERNEL_CSR_GB  memory the stored hop graphs may occupy before the solve
                    regenerates them per prime instead (default 4).
"""

import os
from fractions import Fraction as F

from nlce.core import _kernel

MAX_SUPPORT = _kernel.MAX_SUPPORT
MAX_PARAMS = _kernel.MAX_PARAMS

MODES = {"auto": 0, "csr": 1, "matrix-free": 2}


def flint_version():
    return _kernel.flint_version


class Space:
    """L sites with local dimension d, optionally at fixed total occupation.

    `n=None` leaves the total unconstrained.  Fixing it is what makes the basis
    rank into a dense range, so every model that conserves a particle number or
    magnetization should say so.
    """

    def __init__(self, L, d, n=None):
        if L < 1 or d < 2:
            raise ValueError("need L >= 1 and d >= 2")
        self.L = L
        self.d = d
        self.n = -1 if n is None else int(n)

    def __repr__(self):
        return "Space(L=%d, d=%d, n=%s)" % (
            self.L, self.d, None if self.n < 0 else self.n)


class Term:
    """One local term: a support, a table over it, and a parity mask."""

    def __init__(self, support, out, coef, mask=0):
        self.support = tuple(int(s) for s in support)
        if not 1 <= len(self.support) <= MAX_SUPPORT:
            raise ValueError("support must hold 1 to %d sites" % MAX_SUPPORT)
        if len(set(self.support)) != len(self.support):
            raise ValueError("support sites must be distinct")
        self.out = list(out)
        self.coef = list(coef)
        self.mask = int(mask)
        if self.mask & sum(1 << s for s in self.support):
            raise ValueError("the parity mask must not touch the support")

    @classmethod
    def from_map(cls, space, support, rule, mask=0):
        """Build a term from {in-config: (out-config, coefficient)}.

        Configurations are tuples of occupations on `support`, in its order;
        anything absent from `rule` annihilates the state.  This is the form a
        term is written in on paper, and the packing is this function's problem
        rather than the caller's.
        """
        k = len(support)
        size = space.d ** k
        out = [-1] * size
        coef = [0] * size
        for cfg, (dest, c) in rule.items():
            if len(cfg) != k or len(dest) != k:
                raise ValueError("configurations must cover the support")
            i = _pack(space, cfg)
            out[i] = _pack(space, dest)
            coef[i] = int(c)
        return cls(support, out, coef, mask)

    def transpose(self):
        """The term of the transposed matrix: the table read backwards.

        Well defined when the term maps distinct configurations to distinct
        ones, which every hopping-like term does.  The mask is unchanged --
        it depends only on the multiset of sites the operators sit on, which
        daggering and reversing the product leave alone.
        """
        out = [-1] * len(self.out)
        coef = [0] * len(self.coef)
        for i, o in enumerate(self.out):
            if o < 0:
                continue
            if out[o] >= 0:
                raise ValueError(
                    "this term is not transposable one term at a time: "
                    "configurations %d and %d both map to %d" % (out[o], i, o))
            out[o] = i
            coef[o] = self.coef[i]
        return Term(self.support, out, coef, self.mask)

    def _raw(self):
        return (self.support, self.mask, self.out, self.coef)


def transpose(op):
    """Transpose of an operator, term by term."""
    return [t.transpose() for t in op]


def scale(op, factor):
    """`factor` * operator, the factor folded into every table."""
    factor = int(factor)
    return [Term(t.support, t.out, [c * factor for c in t.coef], t.mask)
            for t in op]


def compose(space, first, second):
    """The operator `first` applied after `second`, as terms.

    Supports merge, so the composite may reach `MAX_SUPPORT` sites; a pair of
    two-site terms is exactly at the limit.  Masks compose by XOR outside the
    merged support, while the part of each string that falls *inside* it
    depends on the configuration and is folded into the table -- which is the
    same factorization the terms themselves rest on, applied once more.
    """
    out = []
    for t1 in first:
        for t2 in second:
            merged = compose_terms(space, t1, t2)
            if merged is not None:
                out.append(merged)
    return out


def compose_terms(space, t1, t2):
    """One term of `compose`, or None when the composite annihilates."""
    support = tuple(sorted(set(t1.support) | set(t2.support)))
    if len(support) > MAX_SUPPORT:
        raise ValueError("composing these terms needs %d sites, over the %d "
                         "the engine packs" % (len(support), MAX_SUPPORT))
    d = space.d
    rule = {}
    for idx in range(d ** len(support)):
        cfg = _unpack(space, idx, len(support))
        st = {support[b]: cfg[b] for b in range(len(support))}
        got = _apply_local(space, t2, st)
        if got is None:
            continue
        mid, c2 = got
        got = _apply_local(space, t1, mid)
        if got is None:
            continue
        end, c1 = got
        c = c1 * c2
        if not c:
            continue
        rule[cfg] = (tuple(end[s] for s in support), c)
    if not rule:
        return None
    mask = (t1.mask ^ t2.mask) & ~sum(1 << s for s in support)
    return Term.from_map(space, support, rule, mask=mask)


def _apply_local(space, term, st):
    """Apply one term to a partial state {site: occupation}, sign included.

    The mask parity is split here: sites inside `st` are known and contribute
    to the coefficient, sites outside it are the caller's business.
    """
    idx, pw = 0, 1
    for s in term.support:
        idx += st[s] * pw
        pw *= space.d
    o = term.out[idx]
    if o < 0:
        return None
    c = term.coef[idx]
    if not c:
        return None
    for k in range(space.L):
        if term.mask >> k & 1 and k in st and st[k] % 2:
            c = -c
    st = dict(st)
    for s in term.support:
        st[s] = o % space.d
        o //= space.d
    return st, c


def _unpack(space, idx, k):
    cfg = []
    for _ in range(k):
        cfg.append(idx % space.d)
        idx //= space.d
    return tuple(cfg)


def _pack(space, cfg):
    i, pw = 0, 1
    for nk in cfg:
        if not 0 <= nk < space.d:
            raise ValueError("occupation %r outside [0, %d)" % (nk, space.d))
        i += int(nk) * pw
        pw *= space.d
    return i


def jw_mask(space, sites, ops):
    """Jordan-Wigner string of a product of fermionic operators.

    `ops` lists the operators right to left as (kind, site) with kind in
    {"c", "cd"}; `sites` is their support.  Bit k is set when an odd number of
    the operators sit at sites above k, which is exactly the parity that the
    anticommutations leave behind outside the support.
    """
    support = set(sites)
    mask = 0
    for k in range(space.L):
        if k in support:
            continue
        if sum(1 for _, s in ops if s > k) % 2:
            mask |= 1 << k
    return mask


class Problem:
    """A model plus the series to compute from it."""

    def __init__(self, space, perturbations, diagonal=(), ed=0,
                 model_space=None):
        self.space = space
        self.perturbations = [list(op) for op in perturbations]
        if not 1 <= len(self.perturbations) <= MAX_PARAMS:
            raise ValueError("need 1 to %d perturbations" % MAX_PARAMS)
        self.diagonal = [(F(c), list(op)) for c, op in diagonal]
        self.ed = F(ed)
        #: (occupations, sign) per model-space vector; the sign carries the
        #: fermionic convention, which must match the one the terms were built
        #: with or the block matrix comes out in a different gauge
        self.model_space = list(model_space or [])
        if not self.model_space:
            raise ValueError("model space must be non-empty")

    def solve(self, order, maxdeg=0, mode="auto", prime_bits=61,
              max_primes=1024, csr_budget_gb=None, report=None):
        """Block series as {key: [[Fraction] * m] * m}."""
        if mode not in MODES:
            raise ValueError("mode must be one of %s" % sorted(MODES))
        if csr_budget_gb is None:
            csr_budget_gb = float(os.environ.get("NLCE_KERNEL_CSR_GB", "4"))

        pert = [[t._raw() for t in op] for op in self.perturbations]
        diag = [[t._raw() for t in op] for _, op in self.diagonal]
        coup = [(c.numerator, c.denominator) for c, _ in self.diagonal]
        ms = [(tuple(int(x) for x in st), int(sign))
              for st, sign in self.model_space]

        blocks, info = _kernel.solve(
            self.space.L, self.space.d, self.space.n, pert, diag, coup,
            (self.ed.numerator, self.ed.denominator), ms, int(order),
            int(maxdeg), MODES[mode], int(prime_bits), int(max_primes),
            float(csr_budget_gb))

        if report is not None:
            report.update(info)
        return {key: [[F(c) for c in row] for row in rows]
                for key, rows in blocks.items()}


    def expectations(self, order, observables, mode="auto", prime_bits=61,
                     max_primes=1024, csr_budget_gb=None, report=None):
        """Ground-state expectation values, one series per observable.

        <A> = <phi|A|psi> / <phi|psi> with the left and right eigenvector
        series of the (non-symmetric) transformed Hamiltonian, which by
        Hellmann-Feynman is dE/dg and so obeys the linked-cluster theorem.
        The K > 1 recursion computes the same numbers one operator at a time;
        this contracts many operators against one stored pair of series, which
        is what a table over site pairs needs.

        Each observable is an operator, or a sequence of operators applied
        right to left.  Returns (energy series, [series per observable]).
        """
        if len(self.perturbations) != 1:
            raise ValueError("expectations needs a single perturbation")
        if len(self.model_space) != 1:
            raise ValueError("expectations needs a one-state model space")
        if mode not in MODES:
            raise ValueError("mode must be one of %s" % sorted(MODES))
        if csr_budget_gb is None:
            csr_budget_gb = float(os.environ.get("NLCE_KERNEL_CSR_GB", "4"))

        chains = []
        for obs in observables:
            if obs and isinstance(obs[0], Term):
                obs = [obs]
            chains.append([[t._raw() for t in op] for op in obs])

        pert = [t._raw() for t in self.perturbations[0]]
        pert_t = [t._raw() for t in transpose(self.perturbations[0])]
        diag = [[t._raw() for t in op] for _, op in self.diagonal]
        coup = [(c.numerator, c.denominator) for c, _ in self.diagonal]
        ref = tuple(int(x) for x in self.model_space[0][0])

        energy, values, info = _kernel.expectations(
            self.space.L, self.space.d, self.space.n, pert, pert_t, diag, coup,
            (self.ed.numerator, self.ed.denominator), ref, chains, int(order),
            MODES[mode], int(prime_bits), int(max_primes), float(csr_budget_gb))

        if report is not None:
            report.update(info)
        return [F(c) for c in energy], [[F(c) for c in row] for row in values]


def energy_series(problem, order, maxdeg=0, **kw):
    """Energy series of a one-dimensional model space.

    Returns {g-multi-index: [c_0..c_order]}, the leading exponent of each key
    having been turned into the position in the list.  With one perturbation
    the only key is (), so a plain series is `energy_series(...)[()]`.
    """
    if len(problem.model_space) != 1:
        raise ValueError("energy_series needs a one-state model space")
    blocks = problem.solve(order, maxdeg=maxdeg, **kw)
    out = {}
    for key, rows in blocks.items():
        out.setdefault(key[1:], [F(0)] * (order + 1))[key[0]] = rows[0][0]
    return out
