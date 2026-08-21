"""Lattice Fourier transforms of a real-space series.

Both the dispersions and the structure factor sum a point-group representative
over its orbit and weight it by cos(q.r); the only difference is what the
series means.  Written once here.
"""

import math
from fractions import Fraction as F

from nlce.core.lattice import apply_point_op

ZERO = F(0)


def expand_to_full(lat, Hr):
    """Spread each point-group representative over its whole orbit.

    The series is constant on an orbit -- the observables are point-group
    invariant -- so this is a fan-out, not an average.
    """
    out = {}
    for cd, s in Hr.items():
        for m in lat.pointgroup:
            out[apply_point_op(m, cd)] = s
    return out


def _position(lat, r):
    return (r[0] * lat.e1[0] + r[1] * lat.e2[0],
            r[0] * lat.e1[1] + r[1] * lat.e2[1])


def cos_transform(lat, Hr, q):
    """Float series of  f(q) = sum_r H(r) cos(q.r)."""
    n = len(next(iter(Hr.values())))
    out = [0.0] * n
    for r, s in expand_to_full(lat, Hr).items():
        x, y = _position(lat, r)
        ph = math.cos(q[0] * x + q[1] * y)
        for k in range(n):
            if s[k]:
                out[k] += ph * float(s[k])
    return out


def cos_transform_exact(lat, Hr, q):
    """Exact rational form of `cos_transform`.

    Only valid where every cos(q.r) is a half-integer, which on the triangular
    lattice holds at Gamma and at K -- the two points the gap is quoted at.
    Anywhere else the transform is genuinely irrational and this raises rather
    than silently rounding.
    """
    n = len(next(iter(Hr.values())))
    out = [ZERO] * n
    for r, s in expand_to_full(lat, Hr).items():
        x, y = _position(lat, r)
        c = math.cos(q[0] * x + q[1] * y)
        cr = F(round(c * 2), 2)
        if abs(float(cr) - c) > 1e-8:
            raise ValueError("phase not half-integral at r=%r (%.6f)" % (r, c))
        for k in range(n):
            if s[k]:
                out[k] += cr * s[k]
    return out
