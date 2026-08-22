"""Kitaev's honeycomb model at strong J_z, and the toric code that comes out.

A worked study built on the `nlce` series engine.  The model is

    H = -J_x sum_{x-links} sx_j sx_k
        -J_y sum_{y-links} sy_j sy_k
        -J_z sum_{z-links} sz_j sz_k

and the limit is |J_z| >> |J_x|, |J_y|, where the z-links lock into dimers and
the 2^n aligned configurations of n dimers form a degenerate manifold.  That
manifold is the model space of a degenerate Bloch problem, which is the m > 1
shape of `nlce.core.kernel`.

What the engine is told is a state space, a diagonal, and two perturbations --
local tables of integers over pairs of sites.  It is told nothing about fluxes,
anyons or the toric code.  What comes back at fourth order is

    -(J_x^2 J_y^2 / 16 |J_z|^3) sum_p Q_p

with Q_p the four-spin plaquette operator, which is Kitaev's result and the
toric-code Hamiltonian.
"""

__version__ = "1.0.0"
