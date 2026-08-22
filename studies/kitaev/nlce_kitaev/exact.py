"""Dense diagonalisation of the patch, to check the series against the model.

The rest of the study is exact rational arithmetic, which guards against the
engine mis-summing a recursion but not against the model handed to it being the
wrong one.  A term with a sign error, a link assigned the wrong axis or a model
space that is not the degenerate manifold would all give a perfectly consistent
series for some other Hamiltonian.  So the patch is also built as a plain
matrix of floats, from the Pauli matrices and nothing else, and diagonalised.

If the series is right through order n, then

    lowest 2^m eigenvalues of H   -   eigenvalues of the truncated H_eff

falls off as lambda^(n+2) -- n+2 rather than n+1, because the odd orders
vanish.  `convergence` prints the ratio between successive halvings of lambda,
which should approach 2^(n+2), and that exponent is a sharper statement than
any single number agreeing: it says the series is right at every order below
the cut and wrong at the first one above it.

The basis is cut to the parity sector the manifold lives in, which is exact
and halves it.  Even so this is 2^L work and it stops being possible somewhere
around fourteen sites; `MAX_SITES` is where it is refused rather than left to
exhaust the machine.
"""

import numpy as np

from nlce_kitaev import model

#: 2^13 by 2^13 doubles is already half a gigabyte
MAX_SITES = 12

_SIGMA_Z = np.array([1.0, -1.0])


def sector(L, parity):
    """The basis states of one down-spin parity, as bitmasks."""
    return [b for b in range(1 << L) if bin(b).count("1") % 2 == parity]


def dense_hamiltonian(patch, jx, jy, jz=1.0, max_sites=MAX_SITES):
    """H on the parity sector holding the manifold, as a real dense matrix.

    Real because each term is: sz sz is diagonal with entries +-1, sx sx flips
    both spins with weight one, and sy sy flips both with a weight that is -1
    when they agree and +1 when they do not.  Only sy alone is imaginary.
    """
    L = patch.L
    if L > max_sites:
        raise ValueError("dense diagonalisation of %d sites needs a 2^%d "
                         "matrix; the study caps it at %d sites"
                         % (L, L, max_sites))
    parity = sum(model.model_states(patch, jz)[0][0]) % 2
    basis = sector(L, parity)
    where = {b: a for a, b in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim))

    for a, b in enumerate(basis):
        spins = _SIGMA_Z[[(b >> s) & 1 for s in range(L)]]
        H[a, a] = -jz * sum(spins[i] * spins[j] for i, j in patch.links["z"])

    for coupling, bonds, sign_rule in (
            (jx, patch.links["x"], lambda up, vp: 1.0),
            (jy, patch.links["y"], lambda up, vp: -1.0 if up == vp else 1.0)):
        for i, j in bonds:
            mask = (1 << i) | (1 << j)
            for a, b in enumerate(basis):
                H[where[b ^ mask], a] -= coupling * sign_rule(
                    (b >> i) & 1, (b >> j) & 1)
    return H


def levels(patch, jx, jy, jz=1.0, count=None, max_sites=MAX_SITES):
    """The lowest `count` eigenvalues of the patch Hamiltonian."""
    ev = np.linalg.eigvalsh(
        dense_hamiltonian(patch, jx, jy, jz, max_sites=max_sites))
    return ev[:count if count is not None else 2 ** patch.n_spins]


def effective_levels(blocks, jx, jy, order=None):
    """Eigenvalues of the truncated effective Hamiltonian, ascending.

    A Bloch effective Hamiltonian need not be symmetric, so this does not
    assume it is; when it happens to be, `eigvals` and `eigvalsh` agree and
    the imaginary parts returned are zero.
    """
    m = len(next(iter(blocks.values())))
    M = np.zeros((m, m))
    for key, rows in blocks.items():
        if order is not None and sum(key) > order:
            continue
        weight = (jx ** key[0]) * (jy ** key[1])
        if weight:
            M += weight * np.array([[float(c) for c in row] for row in rows])
    if np.allclose(M, M.T):
        return np.linalg.eigvalsh(M), 0.0
    ev = np.linalg.eigvals(M)
    return np.sort(ev.real), float(np.max(np.abs(ev.imag)))


def convergence(patch, blocks, lambdas, jz=1.0, order=None,
                max_sites=MAX_SITES):
    """[(lambda, E0 exact, E0 series, max deviation, ratio)] at J_x = J_y.

    The ratio is against the previous row, so it is the factor the error falls
    by when lambda halves.
    """
    rows = []
    previous = None
    for lam in lambdas:
        exact = levels(patch, lam, lam, jz, max_sites=max_sites)
        approx, _ = effective_levels(blocks, lam, lam, order=order)
        err = float(np.max(np.abs(exact - approx)))
        rows.append((lam, float(exact[0]), float(approx[0]), err,
                     None if previous is None or not err else previous / err))
        previous = err
    return rows
