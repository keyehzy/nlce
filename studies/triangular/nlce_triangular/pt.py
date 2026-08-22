"""
Exact (rational-arithmetic) strong-coupling perturbation theory for the
extended Bose-Hubbard model on a finite cluster.

    H = H0 + x*T + (sources)
    H0 = (1/2) sum_i n_i(n_i-1)  +  v * sum_<ij> (n_i-1)(n_j-1)      [units of U]
    T  = sum_<ij> ( b^dag_i b_j + b^dag_j b_i )

x = t/U is the expansion parameter; v = V/U enters the *unperturbed* energies
only (the V term is diagonal in the occupation basis), so for each fixed
rational v we obtain an exact rational series in x.

SIGN CONVENTION: the hopping enters with a *plus* sign, i.e. x > 0 is the
frustrated ("positive hopping") case of the triangular-lattice model.
Elstner & Monien use H_hop = -t*sum(...), so their coefficients a_n^EM in t/U
relate to ours by  a_n = (-1)^n a_n^EM.

RATIONALITY.  Matrix elements sqrt(n_j (n_i+1)) are irrational.  We remove
them by the diagonal similarity transformation  D = diag(prod_i sqrt(n_i!)),
under which
    b^dag_i b_j  ->  matrix element  n_j    (boson moved j -> i)
which is an integer.  Similarity transformations leave every energy series
invariant, and D is a multiple of the identity on each degenerate manifold we
use (all one-doublon states have prod n_i! = 2; all one-holon states have 1),
so the effective Hamiltonians are unchanged as well.

WHERE THE WORK HAPPENS.  The ground-state, effective-Hamiltonian and
multi-parameter series are evaluated by `nlce.core.kernel`, which knows no
physics at all: this module hands it the model as data -- a state space, the
diagonal energy as couplings times integer channels, and the hopping as local
terms -- and gets exact rational series back.  The one-body correlations below
are still Python, because they contract a left and a right eigenvector series
rather than reading a block off the recursion, and the engine does not expose
that yet.
"""

from fractions import Fraction as F

from nlce.core import kernel

ZERO = F(0)


# --------------------------------------------------------------------------
# the model, as data for the engine
# --------------------------------------------------------------------------

def _space(L, N):
    """L sites at total occupation N; nothing can pile deeper than N.

    The floor of 2 is for the empty hole sector of a one-site cluster, where
    N = 0 leaves a single state and a local dimension of one.
    """
    return kernel.Space(L, max(2, N + 1), n=N)


def _hop_terms(space, bonds, weights=None):
    """sum_<ij> [ w_ij b^dag_i b_j + w_ji b^dag_j b_i ], one term per direction.

    The transformed matrix element for moving a boson j -> i is n_j, the source
    occupation in the source state, so each direction is a table over the two
    sites and nothing else.  Masks are zero: bosons carry no exchange sign.
    """
    d = space.d
    out = []
    for b, (i, j) in enumerate(bonds):
        wij, wji = (1, 1) if weights is None else weights[b]
        if wij:
            out.append(kernel.Term.from_map(
                space, (i, j), {(a, c): ((a + 1, c - 1), wij * c)
                                for a in range(d - 1) for c in range(1, d)}))
        if wji:
            out.append(kernel.Term.from_map(
                space, (i, j), {(a, c): ((a - 1, c + 1), wji * a)
                                for a in range(1, d) for c in range(d - 1)}))
    return out


def _diagonal(space, bonds, v):
    """H0 as rational couplings times integer-valued channels."""
    d = space.d
    onsite = [kernel.Term.from_map(
        space, (i,), {(n,): ((n,), n * (n - 1) // 2) for n in range(d)})
        for i in range(space.L)]
    nn = [kernel.Term.from_map(
        space, (i, j), {(a, b): ((a, b), (a - 1) * (b - 1))
                        for a in range(d) for b in range(d)})
        for i, j in bonds]
    return [(F(1), onsite), (F(v), nn)]


# --------------------------------------------------------------------------
# sparse vectors over the occupation basis: dict {state_tuple: Fraction}
# --------------------------------------------------------------------------

def vadd(a, b, c=1):
    """a += c*b (in place on a)."""
    for st, amp in b.items():
        if amp:
            new = a.get(st, ZERO) + c * amp
            if new:
                a[st] = new
            elif st in a:
                del a[st]
    return a


class Cluster:
    """Finite cluster: sites 0..L-1, bonds a list of (i,j) pairs."""

    def __init__(self, L, bonds, v=0, nmax=99):
        self.L = L
        self.bonds = [(min(i, j), max(i, j)) for (i, j) in bonds]
        self.v = F(v)
        self.nmax = nmax

    # ---------------- diagonal energy -------------------------------------
    def e0(self, st):
        e = F(0)
        for n in st:
            if n > 1:
                e += F(n * (n - 1), 2)
        if self.v:
            s = 0
            for i, j in self.bonds:
                s += (st[i] - 1) * (st[j] - 1)
            if s:
                e += self.v * s
        return e

    # ---------------- hopping ---------------------------------------------
    def apply_hop(self, vec, weights=None, bonds=None, transpose=False):
        """Apply sum_<ij> [ w_ij b^dag_i b_j + w_ji b^dag_j b_i ] to vec.

        weights: list parallel to `bonds` of (w_ij, w_ji); default (1,1).
        bonds:   defaults to the cluster bonds; any site pairs are allowed.
        In the transformed basis <n'| b^dag_i b_j |n> = n_j, so the forward
        coefficient for moving a boson j -> i is n_j.  The transpose of that
        matrix moves the boson the same way but weighs it by (n_i + 1), the
        occupation of the destination in the *source* state plus one; this
        gives the left eigenvector of the (non-symmetric) transformed
        Hamiltonian.
        """
        out = {}
        if bonds is None:
            bonds = self.bonds
        nmax = self.nmax
        for st, amp in vec.items():
            if not amp:
                continue
            for bi in range(len(bonds)):
                i, j = bonds[bi]
                if weights is None:
                    wij = wji = 1
                else:
                    wij, wji = weights[bi]
                # move a boson j -> i
                if wij and st[j] > 0 and st[i] < nmax:
                    ns = list(st)
                    ns[i] += 1
                    ns[j] -= 1
                    ns = tuple(ns)
                    w = amp * wij * (st[i] + 1 if transpose else st[j])
                    nv = out.get(ns, ZERO) + w
                    if nv:
                        out[ns] = nv
                    elif ns in out:
                        del out[ns]
                # move a boson i -> j
                if wji and st[i] > 0 and st[j] < nmax:
                    ns = list(st)
                    ns[j] += 1
                    ns[i] -= 1
                    ns = tuple(ns)
                    w = amp * wji * (st[j] + 1 if transpose else st[i])
                    nv = out.get(ns, ZERO) + w
                    if nv:
                        out[ns] = nv
                    elif ns in out:
                        del out[ns]
        return out

    # ---------------- resolvent -------------------------------------------
    def resolvent(self, vec, ED, exclude):
        """(ED - H0)^{-1} Q vec, where Q projects out the states in `exclude`."""
        out = {}
        for st, amp in vec.items():
            if not amp or st in exclude:
                continue
            d = ED - self.e0(st)
            if d == 0:
                raise ZeroDivisionError(
                    "degenerate denominator for state %r at v=%s" % (st, self.v))
            out[st] = amp / d
        return out

    # =====================================================================
    # ground state (Mott, N = L) Rayleigh-Schroedinger series
    # =====================================================================
    def gs_series(self, order, extra=None):
        """Series [E_0, E_1, ..., E_order] of the Mott ground-state energy.

        `extra` is an optional list of (parameter_degree, weights) describing
        additional perturbations; see gs_series_multi for the general case.
        """
        return self.gs_series_multi(order, [])[()]

    def _problem(self, extras, N=None, ed=0, model_space=None):
        """This cluster as a `kernel.Problem`."""
        if self.nmax < self.L:
            raise ValueError(
                "the kernel carries the full occupation basis, but this "
                "cluster truncates it at nmax=%d < L=%d" % (self.nmax, self.L))
        N = self.L if N is None else N
        sp = _space(self.L, N)
        pert = [_hop_terms(sp, self.bonds)]
        pert += [_hop_terms(sp, self.bonds, weights=w) for w in extras]
        if model_space is None:
            model_space = [((1,) * self.L, 1)]
        return kernel.Problem(sp, pert, diagonal=_diagonal(sp, self.bonds, self.v),
                              ed=ed, model_space=model_space)

    def gs_series_multi(self, order, extras, maxdeg=None):
        """Multi-parameter RS series for the Mott ground-state energy.

        Perturbation:  x*T + sum_k g_k * A_k
        where A_k is the hopping reweighted by extras[k], one (w_ij, w_ji) pair
        per bond of this cluster.

        Returns dict {(m_1,...,m_K): [c_0..c_order]} where the key gives the
        powers of g_1..g_K and the list the coefficients of x^n.
        Truncated at total g-degree `maxdeg` (default 2).  By Hellmann-Feynman
        the g^1 coefficients are expectation values and the g^2 coefficients
        susceptibilities.
        """
        K = len(extras)
        if maxdeg is None:
            maxdeg = 2 if K else 0
        return kernel.energy_series(self._problem(extras), order, maxdeg=maxdeg)

    # =====================================================================
    # degenerate (Bloch) effective Hamiltonian for 1 particle / 1 hole
    # =====================================================================
    def heff_series(self, order, sector):
        """Bloch effective Hamiltonian series for the one-quasiparticle sector.

        sector = +1 : one extra boson  (N = L+1), degenerate states = doublon
                      on site j,  E_D = 1  (units of U)
        sector = -1 : one boson removed (N = L-1), degenerate states = holon
                      on site j,  E_D = 0

        Returns  h[u][v] = [c_0..c_order]  for the matrix elements of
        H_eff - E_Mott(cluster) * 1  restricted to the degenerate manifold.
        (The E_Mott subtraction is applied here, as required by the linked
        cluster theorem, cf. Gelfand 1996.)

        The manifold is the model space of a degenerate Bloch problem, which is
        what the engine solves with m > 1; the two sectors differ only in the
        filling, the model states and E_D.
        """
        L = self.L
        ED = F(1) if sector == +1 else F(0)
        model = []
        for j in range(L):
            st = [1] * L
            st[j] = 1 + sector
            model.append((tuple(st), 1))
        pr = self._problem([], N=L + sector, ed=ED, model_space=model)
        blocks = pr.solve(order)
        h = [[[blocks[(k,)][u][w] for k in range(order + 1)] for w in range(L)]
             for u in range(L)]

        # subtract the cluster Mott ground-state energy from the diagonal
        emott = self.gs_series(order)
        for j in range(L):
            for k in range(order + 1):
                h[j][j][k] -= emott[k]
        return h

    # =====================================================================
    # equal-time one-body correlations  < b^dag_u b_w + b^dag_w b_u >
    # =====================================================================
    def gs_left_series(self, order):
        """Left ground-state eigenvector series (right eigenvector of H^T)."""
        ref = tuple([1] * self.L)
        P = {ref}
        psi = [{ref: F(1)}]
        E = [F(0)]
        for k in range(1, order + 1):
            acc = self.apply_hop(psi[k - 1], transpose=True)
            E.append(acc.get(ref, ZERO))
            for m in range(1, k):
                if E[m]:
                    vadd(acc, psi[k - m], -E[m])
            psi.append(self.resolvent(acc, F(0), P))
        return psi, E

    def corr_series(self, order):
        """Series of  < b^dag_u b_w + b^dag_w b_u >  for all site pairs (u,w).

        Returned as a dict (u,w) -> list of coefficients.  Obtained by
        Hellmann-Feynman as dE/dJ for a source J*(b^dag_u b_w + h.c.), which is
        what makes the linked-cluster theorem applicable; it is evaluated as
        <phi|A|psi>/<phi|psi> with the left and right eigenvectors of the
        similarity-transformed Hamiltonian.
        """
        rpsi, Er = self.gs_series_psi(order)
        lpsi, El = self.gs_left_series(order)
        assert Er[:order + 1] == El[:order + 1], "left/right energies differ"

        # norm series  <phi|psi>
        norm = [ZERO] * (order + 1)
        for a in range(order + 1):
            for b in range(order + 1 - a):
                s = ZERO
                la, pb = lpsi[a], rpsi[b]
                if len(la) > len(pb):
                    la, pb = pb, la
                for st, c in la.items():
                    d = pb.get(st)
                    if d:
                        s += c * d
                if s:
                    norm[a + b] += s
        inv = series_inverse(norm, order)

        out = {}
        for u in range(self.L):
            for w in range(self.L):
                if u == w:
                    continue
                num = [ZERO] * (order + 1)
                Apsi = [self.apply_hop(rpsi[b], weights=[(1, 1)],
                                       bonds=[(u, w)]) for b in range(order + 1)]
                for a in range(order + 1):
                    for b in range(order + 1 - a):
                        s = ZERO
                        la, pb = lpsi[a], Apsi[b]
                        if len(la) > len(pb):
                            la, pb = pb, la
                        for st, c in la.items():
                            d = pb.get(st)
                            if d:
                                s += c * d
                        if s:
                            num[a + b] += s
                out[(u, w)] = series_mul(num, inv, order)
        return out

    def expect_series(self, order, applyA):
        """Series of the ground-state expectation <A> = dE/dg for H -> H + g*A.

        `applyA(vec)` must apply the similarity-transformed operator.  Computed
        as <phi|A|psi>/<phi|psi> with the left and right eigenvectors of the
        transformed Hamiltonian; by Hellmann-Feynman this is dE/dg, to which
        the linked-cluster theorem applies.
        """
        rpsi, Er = self.gs_series_psi(order)
        lpsi, El = self.gs_left_series(order)
        assert Er[:order + 1] == El[:order + 1], "left/right energies differ"

        def contract(a, b):
            out = [ZERO] * (order + 1)
            for i in range(order + 1):
                for j in range(order + 1 - i):
                    x, y = a[i], b[j]
                    if len(x) > len(y):
                        x, y = y, x
                    s = ZERO
                    for st, c in x.items():
                        d = y.get(st)
                        if d:
                            s += c * d
                    if s:
                        out[i + j] += s
            return out

        norm = contract(lpsi, rpsi)
        Apsi = [applyA(rpsi[b]) for b in range(order + 1)]
        num = contract(lpsi, Apsi)
        return series_mul(num, series_inverse(norm, order), order)

    def gs_series_psi(self, order):
        """Right ground-state eigenvector series and energy series."""
        ref = tuple([1] * self.L)
        P = {ref}
        psi = [{ref: F(1)}]
        E = [F(0)]
        for k in range(1, order + 1):
            acc = self.apply_hop(psi[k - 1])
            E.append(acc.get(ref, ZERO))
            for m in range(1, k):
                if E[m]:
                    vadd(acc, psi[k - m], -E[m])
            psi.append(self.resolvent(acc, F(0), P))
        return psi, E



def _multi(K, maxdeg):
    """All K-tuples of non-negative ints with sum <= maxdeg."""
    if K == 0:
        yield ()
        return
    for first in range(maxdeg + 1):
        for rest in _multi(K - 1, maxdeg - first):
            yield (first,) + rest

def series_mul(a, b, order):
    out = [ZERO] * (order + 1)
    for i in range(order + 1):
        if not a[i]:
            continue
        for j in range(order + 1 - i):
            if b[j]:
                out[i + j] += a[i] * b[j]
    return out


def series_inverse(a, order):
    """1/a as a power series (a[0] must be non-zero)."""
    out = [ZERO] * (order + 1)
    out[0] = F(1) / a[0]
    for n in range(1, order + 1):
        s = ZERO
        for k in range(1, n + 1):
            if a[k]:
                s += a[k] * out[n - k]
        out[n] = -s / a[0]
    return out
