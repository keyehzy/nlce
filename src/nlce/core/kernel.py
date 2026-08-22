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

    def _raw(self):
        return (self.support, self.mask, self.out, self.coef)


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
