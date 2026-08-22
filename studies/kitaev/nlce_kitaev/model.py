"""The Kitaev honeycomb model as data for the series engine.

    H = -J_x sum_{x-links} sx_j sx_k
        -J_y sum_{y-links} sy_j sy_k
        -J_z sum_{z-links} sz_j sz_k

Digit 0 is spin up and digit 1 is spin down, so sz is diagonal with entries
+1 and -1 and every operator below is an integer table over a pair of sites --
which is what the engine takes.  sy on its own is imaginary and could not be,
but sy_j sy_k is not: it maps |up up> and |down down> to each other with a
minus sign and |up down> and |down up> to each other with a plus, and that is
the whole term.

J_z is carried in the diagonal at a rational coupling, and J_x and J_y are the
two expansion parameters, so a block of the series at key (a, b) is the exact
rational coefficient of J_x^a J_y^b.  Keeping them apart is the point: the
fourth order is not one number but five, and four of them vanish.

The model space is the strong-coupling manifold: 2^n configurations of n
z-dimers, each locked by J_z and all degenerate at -|J_z| times the number of
z-links.  For J_z > 0 a locked dimer is aligned and for J_z < 0 anti-aligned;
either way the two locked configurations of a dimer are the effective spin's
up and down, and the sign of J_z drops out of everything except which physical
states carry it.  That is the |J_z| in Kitaev's fourth-order coefficient, and
`--jz` exists so it can be checked rather than asserted.

H flips spins two at a time, so the number of down spins is conserved modulo
two.  Every model state has the same parity, so the sector containing them is
exact and halves the basis; `parity=False` turns it off, and the two must agree.
"""

from fractions import Fraction as F

from nlce.core import kernel


def zz_terms(space, bonds):
    return [kernel.Term.from_map(space, (i, j), {
        (a, b): ((a, b), (1 - 2 * a) * (1 - 2 * b))
        for a in (0, 1) for b in (0, 1)}) for i, j in bonds]


def xx_terms(space, bonds):
    return [kernel.Term.from_map(space, (i, j), {
        (a, b): ((1 - a, 1 - b), 1)
        for a in (0, 1) for b in (0, 1)}) for i, j in bonds]


def yy_terms(space, bonds):
    return [kernel.Term.from_map(space, (i, j), {
        (a, b): ((1 - a, 1 - b), 1 if a != b else -1)
        for a in (0, 1) for b in (0, 1)}) for i, j in bonds]


def model_states(patch, jz=1):
    """The 2^n locked configurations, indexed by the effective spins.

    State number m has effective spin p down when bit p of m is set, so a
    Pauli string printed by `pauli.decompose` reads left to right in the same
    order as the dimers of the patch.
    """
    jz = F(jz)
    if not jz:
        raise ValueError("J_z must be non-zero: the manifold is what it locks")
    out = []
    for m in range(2 ** patch.n_spins):
        st = [0] * patch.L
        for p, (i, j) in enumerate(patch.dimers):
            down = m >> p & 1
            if jz > 0:
                st[i] = st[j] = down
            else:
                st[i], st[j] = down, 1 - down
        out.append((tuple(st), 1))
    return out


def problem(patch, jz=1, parity=True):
    """The patch as a degenerate `kernel.Problem` in (J_x, J_y)."""
    jz = F(jz)
    states = model_states(patch, jz)
    charges = []
    if parity:
        target = sum(states[0][0]) % 2
        charges.append(kernel.Charge("down", target, [0, 1], modulus=2))
    space = kernel.Space(patch.L, 2, charges=charges)

    return kernel.Problem(
        space,
        [kernel.scale(xx_terms(space, patch.links["x"]), -1),
         kernel.scale(yy_terms(space, patch.links["y"]), -1)],
        diagonal=[(-jz, zz_terms(space, patch.links["z"]))],
        ed=-abs(jz) * len(patch.links["z"]),
        model_space=states)


def blocks(patch, order, jz=1, parity=True, **kw):
    """{(a, b): m-by-m matrix} of the Bloch effective Hamiltonian.

    Only the keys with a + b <= `order` are returned.  The engine indexes the
    first parameter to `order` and the rest to `maxdeg` independently, so
    asking for everything through total order n means asking for a square and
    throwing the corner away.
    """
    got = problem(patch, jz=jz, parity=parity).solve(order, maxdeg=order, **kw)
    return {key: rows for key, rows in got.items() if sum(key) <= order}
