"""The exact hexagon fluxes, and what they look like on the effective spins.

Kitaev's W_p commutes with H exactly, at any couplings, and that is checked
here as Pauli algebra rather than as matrices: a link term sa_j sa_k commutes
with W_p unless exactly one of its two ends carries a Pauli of a different
axis.  Nothing is diagonalised and nothing is approximated.

The reason to have it in a study about perturbation theory is that it explains
the answer.  W_p is a symmetry of the full model, so it survives the projection
onto the strong-coupling manifold, and its projection is an operator on the
effective spins that the effective Hamiltonian must commute with at every
order.  On a locked dimer the two sites of W_p carry sx and sy, whose product
is the effective spin's ty; on a dimer with only one site in the hexagon that
site carries sz, which is the effective spin's tz.  So

    P W_p P = ty tz ty tz

on the four spins around the face, which is Kitaev's Q_p -- and it is a
statement about the symmetry, arrived at without any perturbation theory at
all.  What fourth-order degenerate perturbation theory then produces is a
multiple of it, and `effective.py` checks that every order produces something
in the algebra these generate and nothing else.
"""

from fractions import Fraction as F

from nlce_kitaev import pauli
from nlce_kitaev.model import model_states

#: (carries a flip, phase on |up>, phase on |down>), phases in Z[i]
_SIGMA = {"x": (1, (1, 0), (1, 0)),
          "y": (1, (0, 1), (0, -1)),
          "z": (0, (1, 0), (-1, 0))}


def _cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def commutes_with_hamiltonian(patch, flux):
    """(True, None), or (False, the first link that fails).

    `flux` is {site: pauli letter} as `Patch.flux` returns.
    """
    for typ, bonds in patch.links.items():
        for i, j in bonds:
            odd = sum(1 for s in (i, j) if s in flux and flux[s] != typ)
            if odd % 2:
                return False, (typ, i, j)
    return True, None


def project(patch, flux, jz=1):
    """<a| W_p |b> on the model space, exactly, as (re, im) Fractions.

    W_p is a product of single-site Paulis, hence a monomial matrix, so the
    projection is one pass over the 2^n model states with no linear algebra.
    """
    states = model_states(patch, jz)
    where = {st: a for a, (st, _) in enumerate(states)}
    m = len(states)
    out = [[(F(0), F(0))] * m for _ in range(m)]
    for b, (st, _) in enumerate(states):
        cfg = list(st)
        phase = (1, 0)
        for site, letter in flux.items():
            flip, up, down = _SIGMA[letter]
            phase = _cmul(phase, down if st[site] else up)
            if flip:
                cfg[site] ^= 1
        a = where.get(tuple(cfg))
        if a is not None:
            out[a][b] = (F(phase[0]), F(phase[1]))
    return out


def plaquettes(patch, jz=1):
    """{face: pauli string} for P W_p P, one string per face.

    Raises if a projection is not a single Pauli string with coefficient one,
    which would mean the flux does not survive the projection intact and the
    reading of the fourth-order answer below would not hold.
    """
    out = {}
    for face in patch.faces:
        terms = pauli.decompose(project(patch, patch.flux(face), jz),
                                patch.n_spins)
        if len(terms) != 1:
            raise ValueError("P W_p P for face %r is not a single Pauli "
                             "string: %s" % (face, pauli.format_operator(terms)))
        string, coef = next(iter(terms.items()))
        if coef != (F(1), F(0)):
            raise ValueError("P W_p P for face %r came out as %s * %s"
                             % (face, pauli.format_coefficient(coef), string))
        out[face] = string
    return out


def algebra(patch, jz=1):
    """{pauli string: the faces whose fluxes multiply to it}.

    The 2^F products of distinct plaquette operators.  They commute, so each
    product is Hermitian and its phase is a sign, which is returned with it as
    the leading entry of the tuple.
    """
    qs = plaquettes(patch, jz)
    faces = list(patch.faces)
    out = {}
    for m in range(2 ** len(faces)):
        chosen = [f for p, f in enumerate(faces) if m >> p & 1]
        k, string = 0, pauli.identity(patch.n_spins)
        for f in chosen:
            j, string = pauli.multiply(string, qs[f])
            k = (k + j) % 4
        if k % 2:
            raise ValueError("the plaquette product for %r is not Hermitian"
                             % (chosen,))
        out[string] = (1 if k == 0 else -1, tuple(chosen))
    return out
