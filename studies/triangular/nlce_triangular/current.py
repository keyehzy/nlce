"""The chiral bond-current pattern of the triangular lattice.

Condensation at K = (4pi/3, 0) produces the bond-current pattern
J_{p->q} = sin(K.(r_q - r_p)).  With the three-sublattice label
l(a,b) = (2a + b) mod 3 this is just S(p->q) = +1 if l(q) = l(p)+1 (mod 3) and
-1 otherwise, so

    j = sum_{<pq>} S(p->q) * i ( b^dag_p b_q - b^dag_q b_p ) .

j is odd under the 60 degree rotation and under inversion, and odd under time
reversal: exactly the point-group-odd, T-odd chiral channel.  Under the mirror
about the a1 axis the pattern is invariant; under C6 it changes sign.  Since
the observables built from it are quadratic in j, every point-group image of a
cluster carries the same weight.

The sign pattern is a property of the *embedding*, not of the abstract graph:
two clusters can share a certificate, carry different patterns, and have
different susceptibilities.  Feeding this rule to a `SignedClassifier` is what
keeps them apart.
"""

from nlce.expansion.classify import SignedClassifier


def sublattice(s):
    """Three-sublattice label of a triangular-lattice site."""
    return (2 * s[0] + s[1]) % 3


def chiral_sign(p, q):
    """+1 if l(q) = l(p)+1 (mod 3), else -1."""
    return 1 if (sublattice(q) - sublattice(p)) % 3 == 1 else -1


#: classes for the chiral channel: (certificate, canonical current pattern)
CHIRAL = SignedClassifier(chiral_sign, tag="chiral")
