"""Rate-independent line shear for two axial fields, in meters and newtons."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .ambient import MaterialBlockOwner, MaterialIdentity, MaterialPointState, StationOwner
from .plasticity import kinematic_return


@dataclass(frozen=True, slots=True)
class BondYield:
    """Threshold per unit member length and kinematic hardening per unit slip."""

    yield_N_m: float
    hardening_N_m2: float = 0.0

    def __post_init__(self):
        for key in ("yield_N_m", "hardening_N_m2"):
            object.__setattr__(self, key, exact_real(getattr(self, key), key))
        if self.yield_N_m <= 0 or self.hardening_N_m2 < 0:
            raise ValueError("Positive line strength and nonnegative hardening required")


@dataclass(frozen=True, slots=True, eq=False)
class BondTrial:
    trial: MaterialPointState
    traction_N_m: np.ndarray
    tangent_N_m2: np.ndarray
    potential_J: float
    dissipation_J: float


class DistributedBond:
    """Two ordered Gauss points per element. Positive slip means tube minus core."""

    def __init__(self, lengths_m, k_N_m2, law):
        self.k = exact_real(k_N_m2, "k_N_m2")
        if type(law) is not BondYield or self.k <= 0 or not isfinite(self.k + law.hardening_N_m2):
            raise ValueError("Invalid distributed bond")
        self.law = law
        n = len(lengths_m)
        lengths = real_array(lengths_m, (n,))
        if n == 0 or np.any(lengths <= 0):
            raise ValueError("Positive lengths required")
        self.weights = real_array(np.repeat(lengths / 2, 2), (2 * n,))
        t = (1 + np.array([-1.0, 1.0]) / np.sqrt(3)) / 2
        # See AXIAL_BOND.md. Linear interpolation of tube minus core slip, in meters.
        # The line law reuses the scalar consistency solution in steel_bilinear_kinematic.
        self.B = real_array(np.column_stack([1 - t, t - 1, t, -t]), (2, 4))
        key = "/".join(x.hex() for x in (self.k, law.yield_N_m, law.hardening_N_m2))
        owner = MaterialBlockOwner(StationOwner("transfer", "bond_gauss_2"), 0)
        self.start = MaterialPointState(
            MaterialIdentity("structfem.bond.kinematic", "1", key),
            np.arange(2 * n, dtype=np.int64),
            {name: np.zeros(2 * n) for name in ("slip_m", "plastic_m", "accumulated_m")},
            owner=owner,
        )

    def evaluate(self, parent, local):
        if not self.start.shares_contract(parent):
            raise ValueError("Foreign bond block")
        shape = self.weights.shape
        u = real_array(local, (shape[0] // 2, 4))
        s = (u @ self.B.T).ravel()
        prev = parent.field("slip_m")
        old = parent.field("plastic_m")
        acc = parent.field("accumulated_m")
        y, h = self.law.yield_N_m, self.law.hardening_N_m2
        q, k, plastic, total, _ = np.array(
            [
                (self.k * (e - p), self.k, p, a, 0)
                if e == last
                else kinematic_return(float(e), float(p), float(a), self.k, y, h)
                for e, last, p, a in zip(s, prev, old, acc, strict=True)
            ]
        ).T
        trial = parent.advance(dict(slip_m=s, plastic_m=plastic, accumulated_m=total))
        density = 0.5 * self.k * (s - plastic) ** 2 + 0.5 * h * plastic**2 + y * abs(plastic - old)
        potential = float(self.weights @ density)
        dissipation = float(y * (self.weights @ total))
        if not isfinite(potential) or not isfinite(dissipation):
            raise ArithmeticError("Nonfinite interface energy")
        return BondTrial(trial, real_array(q, shape), real_array(k, shape), potential, dissipation)

    def operators(self, result):
        if not self.start.shares_contract(result.trial):
            raise ValueError("Foreign bond result")
        f = (self.weights * result.traction_N_m).reshape(-1, 2) @ self.B
        k = (self.weights * result.tangent_N_m2).reshape(-1, 2)
        return f, np.einsum("gi,ng,gj->nij", self.B, k, self.B)
