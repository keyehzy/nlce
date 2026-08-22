"""RESULTS.md: everything the study claims, recomputed from scratch.

There is no stored data directory here and nothing to migrate.  The whole
study is a few seconds of work, so the report recomputes rather than reads,
and a number in it that has gone stale is a number that no longer holds.
"""

from fractions import Fraction as F

from nlce_kitaev import effective as eff
from nlce_kitaev import exact, flux, model, pauli
from nlce_kitaev.lattice import PATCHES

#: J_z values that share nothing but the sign of the manifold they lock
JZ_SCAN = [F(1), F(-1), F(2), F(1, 2), F(2, 3)]

LAMBDAS = [0.2, 0.1, 0.05, 0.025]


def _order_table(patch, terms, jz=1):
    lines = ["| order | block | H_eff over the fluxes |",
             "|---|---|---|"]
    for key in eff.keys_by_order(terms):
        lines.append("| %d | `J_x^%d J_y^%d` | `%s` |"
                     % (sum(key), key[0], key[1],
                        eff.format_flux_operator(patch, terms[key], jz)))
    return lines


def _convergence_table(patch, blocks, order, jz=1.0):
    lines = ["| lambda | lowest level, exact | lowest level, series "
             "| max deviation | ratio |", "|---|---|---|---|---|"]
    for lam, e, a, err, ratio in exact.convergence(
            patch, blocks, LAMBDAS, jz=jz, order=order):
        lines.append("| %g | %.12f | %.12f | %.2e | %s |"
                     % (lam, e, a, err, "" if ratio is None
                        else "x%.1f" % ratio))
    return lines


def _beyond_section(verbose=False):
    """Sixth order: still only fluxes, but no longer the lattice's numbers."""
    out = ["## Past fourth order", "",
           "The engine does not stop at four. Sixth order is where the two "
           "faces of a patch first talk to each other, and what appears is "
           "`Q0 * Q1` -- a product of fluxes, not a new operator. That has to "
           "be so: every W_p commutes with H exactly, so it commutes with "
           "H_eff at every order, and on this manifold the fluxes and their "
           "products exhaust the commutant. The expansion cannot leave the "
           "gauge structure even if the order is pushed.", "",
           "The coefficients, though, are the patch's and not the lattice's. "
           "A sixth-order process is free to wander off any of these patches, "
           "and the two patches below disagree about `J_x^2 J_y^4` while "
           "agreeing exactly about `J_x^2 J_y^2`:", "",
           "| block | `plaquette` | `stack` |", "|---|---|---|"]

    small = PATCHES["plaquette"]
    big = PATCHES["stack"]
    if verbose:
        print("sixth order", flush=True)
    a = eff.decomposition(small, order=6)
    b = eff.decomposition(big, order=6)
    for key in [(2, 2), (2, 4), (4, 2), (3, 3)]:
        out.append("| `J_x^%d J_y^%d` | `%s` | `%s` |"
                   % (key[0], key[1],
                      eff.format_flux_operator(small, a.get(key, {})),
                      eff.format_flux_operator(big, b.get(key, {}))))
    out += ["",
            "Which is the honest reading of the whole exercise: fourth order "
            "is a statement about the lattice because a fourth-order process "
            "has nowhere to go but around one hexagon, and everything above "
            "it needs patches these do not reach.", ""]
    return out


def build(order=4, patches=None, verbose=False):
    names = patches or ["plaquette", "stack", "row"]
    out = ["# Kitaev's honeycomb at strong J_z, from local tables only", "",
           "Recomputed by `kitaev-tc report`; every number below is exact "
           "rational arithmetic except the diagonalisation cross-checks.", ""]

    out += ["## What is handed to the engine", "",
            "A state space of L two-state sites in one parity sector, a "
            "diagonal `-J_z sum sz sz`, and two perturbations `-sum sx sx` "
            "and `-sum sy sy` as integer tables over pairs of sites. The "
            "model space is the 2^n locked dimer configurations. No flux, "
            "plaquette or toric-code operator appears anywhere in the input.",
            ""]

    for name in names:
        patch = PATCHES[name]
        if verbose:
            print("patch %s" % name, flush=True)
        terms = eff.decomposition(patch, order=order)
        stray = eff.outside_flux_algebra(patch, terms)

        out += ["## Patch `%s`" % name, "",
                patch.describe(), "", "```", patch.render(), "```", "",
                "The number on a z-link is the effective spin it becomes, "
                "and a Pauli string is read left to right in that order.", ""]

        out += ["| face | corner | effective spins | W_p projected | "
                "[W_p, H] = 0 |", "|---|---|---|---|---|"]
        for i, face in enumerate(patch.faces):
            ok, _ = flux.commutes_with_hamiltonian(patch, patch.flux(face))
            out.append("| Q%d | %s | %s | `%s` | %s |"
                       % (i, face, patch.face_dimers(face),
                          flux.plaquettes(patch)[face], "yes" if ok else "NO"))
        out += [""]

        out += _order_table(patch, terms) + [""]
        out += ["Strings outside the algebra generated by the fluxes: **%s**."
                % (", ".join("`%s`" % s for s in stray) if stray else "none"),
                ""]

        if patch.L <= exact.MAX_SITES:
            if verbose:
                print("  diagonalising", flush=True)
            out += ["Against dense diagonalisation of the same patch, "
                    "truncating the series at order %d:" % order, ""]
            out += _convergence_table(
                patch, model.blocks(patch, order), order) + [""]
            out += ["The deviation falls by 2^%d = %d per halving of lambda, "
                    "which is the first order the truncation misses -- order "
                    "%d, the odd orders being zero."
                    % (order + 2, 2 ** (order + 2), order + 2), ""]
        else:
            out += ["Dense diagonalisation is refused above %d sites; this "
                    "patch has %d." % (exact.MAX_SITES, patch.L), ""]

    patch = PATCHES["plaquette"]
    out += ["## The J_z dependence", "",
            "Kitaev's coefficient is `-J_x^2 J_y^2 / 16 |J_z|^3`. The sign of "
            "J_z decides whether a locked dimer is aligned or anti-aligned "
            "and nothing else, so only its magnitude survives:", "",
            "| J_z | coefficient of Q_p at `J_x^2 J_y^2` | Kitaev | agrees |",
            "|---|---|---|---|"]
    for jz in JZ_SCAN:
        terms = eff.decomposition(patch, order=4, jz=jz)
        got = eff.plaquette_coefficient(patch, terms, patch.faces[0], jz=jz)
        want = eff.kitaev_fourth_order(jz)
        out.append("| %s | %s | %s | %s |"
                   % (jz, pauli.format_coefficient(got), want,
                      "yes" if got == (want, F(0)) else "NO"))
    out += [""]

    out += _beyond_section(verbose)

    out += ["## The result", "",
            "Through fourth order, on every patch and at every J_z tried,", "",
            "    H_eff = E(J_x, J_y, J_z) * 1  -  (J_x^2 J_y^2 / 16 |J_z|^3) "
            "sum_p Q_p", "",
            "with `Q_p = ty tz ty tz` on the four effective spins around a "
            "face -- the same operator the projection of Kitaev's exact "
            "conserved flux gives, and the toric-code Hamiltonian. First and "
            "third order vanish; second order is a constant.", "",
            "The fourth-order coefficient is the lattice's rather than the "
            "patch's: a fourth-order process on this manifold has to traverse "
            "a closed hexagon, and a hexagon that fits in a patch has all "
            "four of its non-z links there. The constants are not -- they "
            "count links, and a finite patch is missing some.", ""]
    return "\n".join(out)
