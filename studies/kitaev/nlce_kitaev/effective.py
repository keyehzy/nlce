"""The effective Hamiltonian, order by order, as an operator on the fluxes.

This is the part of the study that produces the answer.  It hands the patch to
the engine as a degenerate Bloch problem, resolves each block of the resulting
series in Pauli strings, and then asks one question of each: is the string a
product of hexagon fluxes?

It has to be.  W_p commutes with H exactly, so it commutes with the effective
Hamiltonian at every order, and the strong-coupling manifold is small enough
that the fluxes and their products exhaust the commutant.  Checking it anyway
is worth the few lines, because it is the statement that the expansion has not
lost the gauge structure at any order -- and because the check is what turns
the fourth-order block from a 16-by-16 matrix into `-1/16 Q_p`.

The order-four coefficient is the one that means something in the
thermodynamic limit.  A fourth-order process on this manifold has to traverse
a closed hexagon, and a hexagon that fits in the patch has all four of its
links there, so the coefficient is the lattice's and not the patch's.  Sixth
order is not: those processes can leave any of these patches, so what is
reported past order four is the patch's own number, and the report sets two
patches side by side to show it moving.  The constants are patch-dependent at
every order for the same reason -- they count links, and a finite patch is
missing some.
"""

from fractions import Fraction as F

from nlce_kitaev import flux, model, pauli


def decomposition(patch, order=4, jz=1, parity=True, **kw):
    """{(a, b): {pauli string: (re, im)}} for the J_x^a J_y^b block."""
    blocks = model.blocks(patch, order, jz=jz, parity=parity, **kw)
    return {key: pauli.decompose(rows, patch.n_spins)
            for key, rows in blocks.items()}


def keys_by_order(terms, order=None):
    return [k for k in sorted(terms, key=lambda k: (sum(k), k))
            if order is None or sum(k) == order]


def outside_flux_algebra(patch, terms, jz=1):
    """The strings appearing in `terms` that are not products of fluxes."""
    known = set(flux.algebra(patch, jz))
    return sorted({s for block in terms.values() for s in block} - known)


def as_flux_operator(patch, block, jz=1):
    """One block rewritten over the fluxes: {faces tuple: coefficient}.

    The empty tuple is the constant.  Raises if the block contains anything
    the fluxes do not generate, which `outside_flux_algebra` reports on more
    gently.
    """
    table = flux.algebra(patch, jz)
    out = {}
    for string, coef in block.items():
        if string not in table:
            raise ValueError("%s is not a product of hexagon fluxes" % string)
        sign, faces = table[string]
        out[faces] = (coef[0] * sign, coef[1] * sign)
    return out


def plaquette_coefficient(patch, terms, face, key=(2, 2), jz=1):
    """The coefficient of the single flux Q_face in one block."""
    block = as_flux_operator(patch, terms.get(key, {}), jz)
    return block.get((face,), (F(0), F(0)))


def format_flux_operator(patch, block, jz=1):
    """A block as `1/32 * 1  -  1/16 * Q0`, the constant first."""
    rewritten = as_flux_operator(patch, block, jz)
    named = {}
    for faces, coef in rewritten.items():
        if not faces:
            named["1"] = coef
        else:
            named["*".join("Q%d" % patch.faces.index(f) for f in faces)] = coef
    order = sorted(named, key=lambda s: (s != "1", len(s), s))
    return pauli.format_sum([(name, named[name]) for name in order])


def kitaev_fourth_order(jz=1):
    """Kitaev's coefficient of Q_p at J_x^2 J_y^2: -1 / (16 |J_z|^3)."""
    return -F(1, 16) / abs(F(jz)) ** 3
