"""The measurable quantities, each a plug-in for `expansion.engine.run`."""

from nlce_triangular.observables.chiral import CHI, M0
from nlce_triangular.observables.energy import ENERGY
from nlce_triangular.observables.structure import SQ

#: CLI / driver name -> observable
OBSERVABLES = {o.name: o for o in (ENERGY, CHI, M0, SQ)}

__all__ = ["CHI", "ENERGY", "M0", "SQ", "OBSERVABLES"]
