"""Command line for the Kitaev strong-J_z study.

    kitaev-tc patches                     # the patches and their geometry
    kitaev-tc heff plaquette              # H_eff order by order, over the fluxes
    kitaev-tc heff stack --order 6 --pauli
    kitaev-tc flux plaquette              # the exact fluxes and their projections
    kitaev-tc check plaquette             # against dense diagonalisation
    kitaev-tc scan                        # the |J_z|^3 in Kitaev's coefficient
    kitaev-tc report                      # all of it, into RESULTS.md

Nothing is stored and nothing is cached: the whole study is a few seconds of
work, so every command recomputes.
"""

import argparse
import os
import sys
from fractions import Fraction as F

from nlce_kitaev import effective as eff
from nlce_kitaev import exact, flux, model, pauli, report
from nlce_kitaev.lattice import PATCHES


def _patch(name):
    return PATCHES[name]


def _common(p):
    p.add_argument("patch", nargs="?", choices=sorted(PATCHES),
                   default="plaquette")
    p.add_argument("--jz", type=F, default=F(1),
                   help="J_z as a rational; the sign picks the manifold and "
                        "only the magnitude reaches the answer (default 1)")


def cmd_patches(a):
    for name in sorted(PATCHES):
        patch = PATCHES[name]
        print(patch.describe())
        print(patch.render())
        print("  dimers %s" % [tuple(d) for d in patch.dimers])
        for i, face in enumerate(patch.faces):
            print("  Q%d at face %s on effective spins %s"
                  % (i, face, patch.face_dimers(face)))
        print()


def cmd_heff(a):
    patch = _patch(a.patch)
    print(patch.describe())
    print(patch.render())
    terms = eff.decomposition(patch, order=a.order, jz=a.jz,
                              parity=not a.no_parity)
    print()
    for key in eff.keys_by_order(terms):
        if a.pauli:
            body = pauli.format_operator(terms[key])
        else:
            body = eff.format_flux_operator(patch, terms[key], a.jz)
        print("  J_x^%d J_y^%d  %s" % (key[0], key[1], body))
    stray = eff.outside_flux_algebra(patch, terms, a.jz)
    print()
    print("  strings outside the flux algebra: %s"
          % (", ".join(stray) if stray else "none"))


def cmd_flux(a):
    patch = _patch(a.patch)
    print(patch.describe())
    print(patch.render())
    print()
    projections = flux.plaquettes(patch, a.jz)
    for i, face in enumerate(patch.faces):
        W = patch.flux(face)
        ok, why = flux.commutes_with_hamiltonian(patch, W)
        print("  Q%d  face %s" % (i, face))
        print("      W_p = %s" % " ".join(
            "s%s[%d]" % (letter, site) for site, letter in sorted(W.items())))
        print("      [W_p, H] = 0 : %s%s"
              % (ok, "" if ok else "  fails on the %s-link %d-%d" % why))
        print("      P W_p P     : %s" % projections[face])


def cmd_check(a):
    patch = _patch(a.patch)
    if patch.L > exact.MAX_SITES:
        print("dense diagonalisation is refused above %d sites; %s has %d"
              % (exact.MAX_SITES, a.patch, patch.L))
        return
    blocks = model.blocks(patch, a.order, jz=a.jz)
    print(patch.describe())
    print("  series truncated at order %d, J_x = J_y = lambda, J_z = %s"
          % (a.order, a.jz))
    print("  %-8s %-20s %-20s %-11s %s"
          % ("lambda", "lowest, exact", "lowest, series", "max dev", "ratio"))
    for lam, e, s, err, ratio in exact.convergence(
            patch, blocks, a.lam, jz=float(a.jz), order=a.order):
        print("  %-8g %-20.12f %-20.12f %-11.2e %s"
              % (lam, e, s, err, "" if ratio is None else "x%.1f" % ratio))
    print("  expected ratio 2^%d = %d" % (a.order + 2, 2 ** (a.order + 2)))


def cmd_scan(a):
    patch = _patch(a.patch)
    print("coefficient of Q_p at J_x^2 J_y^2, on patch %s" % patch.name)
    print("  %-8s %-14s %-14s %s" % ("J_z", "computed", "-1/(16|J_z|^3)", "ok"))
    for jz in report.JZ_SCAN:
        terms = eff.decomposition(patch, order=4, jz=jz)
        got = eff.plaquette_coefficient(patch, terms, patch.faces[0], jz=jz)
        want = eff.kitaev_fourth_order(jz)
        print("  %-8s %-14s %-14s %s"
              % (jz, pauli.format_coefficient(got), want,
                 "yes" if got == (want, F(0)) else "NO"))


def cmd_report(a):
    text = report.build(order=a.order, verbose=not a.quiet)
    path = os.path.join(a.outdir, "RESULTS.md")
    os.makedirs(a.outdir, exist_ok=True)
    with open(path, "w") as f:
        f.write(text + "\n")
    print("wrote %s" % path)


def build_parser():
    p = argparse.ArgumentParser(
        prog="kitaev-tc", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("patches", help="the patches and their geometry")
    q.set_defaults(func=cmd_patches)

    h = sub.add_parser("heff", help="the effective Hamiltonian, order by order")
    _common(h)
    h.add_argument("--order", type=int, default=4,
                   help="highest total order in (J_x, J_y); default 4")
    h.add_argument("--pauli", action="store_true",
                   help="print raw Pauli strings instead of flux products")
    h.add_argument("--no-parity", action="store_true",
                   help="carry the full 2^L basis rather than one parity "
                        "sector; the two must agree")
    h.set_defaults(func=cmd_heff)

    f = sub.add_parser("flux", help="the exact hexagon fluxes")
    _common(f)
    f.set_defaults(func=cmd_flux)

    c = sub.add_parser("check", help="against dense diagonalisation")
    _common(c)
    c.add_argument("--order", type=int, default=4)
    c.add_argument("--lam", type=float, nargs="+", default=report.LAMBDAS,
                   help="the J_x = J_y values to compare at")
    c.set_defaults(func=cmd_check)

    s = sub.add_parser("scan", help="the |J_z|^3 in Kitaev's coefficient")
    _common(s)
    s.set_defaults(func=cmd_scan)

    r = sub.add_parser("report", help="recompute everything into RESULTS.md")
    r.add_argument("--order", type=int, default=4)
    r.add_argument("--outdir", default=".")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=cmd_report)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
        sys.stdout.flush()
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
