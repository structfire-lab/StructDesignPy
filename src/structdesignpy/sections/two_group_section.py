"""FD101 S10 candidate: stateless two-group section integration in SI units.

Input order: [eps_t, eps_c, kappa_1_m]. Output order: [N_t, N_c, M].
The t/c labels are fixed material-group identities, not stress-sign classifiers.
Compression is negative. The longitudinal axis is x, section coordinate is y.
No constitutive evaluation, beam kinematics, history or state acceptance occurs here.
"""

from dataclasses import dataclass

import numpy as np

GROUP_ORDER = ("t", "c")


def _real_array(value, shape, name):
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name}: expected real numeric array of shape {shape}")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name}: nonfinite value")
    # Immutable backing also isolates the input from caller-side mutations.
    return np.frombuffer(result.tobytes(), dtype=np.float64).reshape(shape)


def _ids(value):
    if (
        type(value) is not tuple
        or not value
        or any(type(x) is not str or not x or x.strip() != x for x in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError("fiber_ids: nonempty tuple of unique canonical strings required")
    return value


def _groups(value, n):
    if (
        type(value) is not tuple
        or len(value) != n
        or any(type(x) is not str or x not in GROUP_ORDER for x in value)
        or set(value) != set(GROUP_ORDER)
    ):
        raise ValueError("groups: ordered t/c labels with both groups present required")
    return value


def _finite_result(value, shape, name):
    if not np.isfinite(value).all():
        raise FloatingPointError(f"nonfinite section {name}")
    return _real_array(value, shape, name)


@dataclass(frozen=True, slots=True, eq=False)
class GroupSectionResult:
    """Ordered strain, force and tangent arrays; returned arrays are immutable."""

    fiber_ids: tuple[str, ...]
    strain: np.ndarray
    force: np.ndarray  # [N, N, N*m]
    tangent: np.ndarray  # work-conjugate mixed SI units


@dataclass(frozen=True, slots=True, eq=False)
class GroupSection:
    """Fixed discrete fiber geometry with independently owned t and c groups."""

    fiber_ids: tuple[str, ...]
    groups: tuple[str, ...]
    y_m: np.ndarray
    area_m2: np.ndarray

    def __post_init__(self):
        ids = _ids(self.fiber_ids)
        n = len(ids)
        _groups(self.groups, n)
        object.__setattr__(self, "y_m", _real_array(self.y_m, (n,), "y_m"))
        area = _real_array(self.area_m2, (n,), "area_m2")
        if (area <= 0).any():
            raise ValueError("area_m2: strictly positive fiber areas required")
        object.__setattr__(self, "area_m2", area)

    @property
    def strain_map(self):
        """Section strain map, with columns in the fixed t/c/curvature order."""
        b = np.column_stack(
            (
                [g == "t" for g in self.groups],
                [g == "c" for g in self.groups],
                -self.y_m,
            )
        )
        return _real_array(b, (len(self.fiber_ids), 3), "B")

    def fiber_strain(self, strain_basic):
        """Return ordered fiber strains for external constitutive evaluation."""
        e = _real_array(strain_basic, (3,), "strain_basic")
        with np.errstate(over="ignore", invalid="ignore"):
            strain = self.strain_map @ e
        return _finite_result(strain, (len(self.fiber_ids),), "strain")

    def _response_inputs(self, fiber_ids, stress_Pa, tangent_Pa):
        if _ids(fiber_ids) != self.fiber_ids:
            raise ValueError("fiber_ids: response identity/order differs from section")
        n = len(self.fiber_ids)
        stress = _real_array(stress_Pa, (n,), "stress_Pa")
        tangent = _real_array(tangent_Pa, (n,), "tangent_Pa")
        # Negative and zero material tangents are valid local response inputs.
        return stress, tangent

    def evaluate(self, strain_basic, *, fiber_ids, stress_Pa, tangent_Pa):
        """Integrate caller-supplied stresses/tangents at the supplied basic strain.

        The caller is responsible for evaluating each stress and its scalar
        derivative d(sigma)/d(eps) at the matching fiber strain and parent state.
        Identity/order are checked here; material-state provenance is not inferred.
        """
        strain = self.fiber_strain(strain_basic)
        stress, tangent = self._response_inputs(fiber_ids, stress_Pa, tangent_Pa)
        b = self.strain_map
        with np.errstate(over="ignore", invalid="ignore"):
            force = b.T @ (self.area_m2 * stress)
            d = b.T @ ((self.area_m2 * tangent)[:, None] * b)
        return self._result(strain, force, d)

    def _result(self, strain, force, d):
        # Do not average, regularize, or otherwise modify the computed tangent.
        return GroupSectionResult(
            self.fiber_ids,
            strain,
            _finite_result(force, (3,), "force"),
            _finite_result(d, (3, 3), "tangent"),
        )

    def shifted_origin(self, offset_m):
        """Return geometry relative to new origin at old coordinate +offset_m."""
        offset = _real_array(offset_m, (), "offset_m").item()
        with np.errstate(over="ignore", invalid="ignore"):
            y = self.y_m - offset
        return GroupSection(self.fiber_ids, self.groups, y, self.area_m2)

    @classmethod
    def from_s07_layout(cls, layout, *, group_by_material):
        """Adapt actual S07 FiberLayout3D, with explicit material-index mapping.

        The z coordinate is intentionally unused by this planar operator. The
        mapping must cover exactly the present material indices; no inference
        from material name, location, or stress sign is performed.
        """
        from structdesignpy.sections.fiber_geometry import FiberLayout3D

        if type(layout) is not FiberLayout3D:
            raise ValueError("expected S07 FiberLayout3D")
        if (
            type(group_by_material) is not dict
            or any(type(k) is not int for k in group_by_material)
            or set(group_by_material) != set(map(int, layout.material_index))
        ):
            raise ValueError("group_by_material: exact material index coverage required")
        groups = tuple(group_by_material[int(i)] for i in layout.material_index)
        return cls(layout.fiber_id, groups, layout.centroid_loc_yz_m[:, 0], layout.area_m2)


def origin_transform(offset_m):
    """Return T mapping old basic strains to new: e_new = T @ e_old.

    For origin shift +d, y_new=y_old-d. Force and tangent transform as
    F_new=T^{-T} F_old and D_new=T^{-T} D_old T^{-1}.
    """
    d = _real_array(offset_m, (), "offset_m").item()
    return _real_array([[1, 0, -d], [0, 1, -d], [0, 0, 1]], (3, 3), "T")


def evaluate_s07(layout, *, group_by_material, strain_basic, fiber_ids, stress_Pa, tangent_Pa):
    """Use the actual S07 fiber_resultants kernel with the new two-group B map.

    Optional adapter; the standalone NumPy path requires no structdesignpy.
    No AmbientFiberSection material state is created or accepted.
    """
    from structdesignpy.sections.fiber_geometry import fiber_resultants

    section = GroupSection.from_s07_layout(layout, group_by_material=group_by_material)
    strain = section.fiber_strain(strain_basic)
    stress, tangent = section._response_inputs(fiber_ids, stress_Pa, tangent_Pa)
    force, d = fiber_resultants(layout, section.strain_map, stress, tangent)
    return section._result(strain, force, d)
