"""Prismatic linear beam fields, fixed-direction loads and static end releases.

Research only. Existing StructDesignPy reference operators and ordered DOFs are
reused. No nonlinear, thermal, warping or released dynamic operator is implied.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.elements.element_mass import FrameMass, _congruence, _hermite, _mass_value
from structdesignpy.elements.frame2d import ElasticFrame2D
from structdesignpy.elements.frame3d import ElasticFrame3D
from structdesignpy.elements.linear import LinearOperators
from structdesignpy.solvers import LinearMember


def _positive(value, name):
    value = exact_real(value, name)
    if value <= 0:
        raise ValueError(f"positive {name} required")
    return value


def _frozen(value):
    return real_array(value, np.shape(value))


def effective_shear_area(area_m2, correction):
    """Explicit kappa*A, not a default section-dependent shear correction."""
    return _positive(_positive(area_m2, "area") * _positive(correction, "kappa"), "As")


def _base_geometry(base):
    if type(base) is ElasticFrame2D:
        length = base._geometry()[0]
        return length, 2, base.area_m2, (([1, 2, 4, 5], base.E_Pa * base.I_m4, base.I_m4, 1.0),)
    if type(base) is ElasticFrame3D:
        sec = base.section
        return (
            base.frame.length_m,
            3,
            sec.area_m2,
            (
                ([1, 5, 7, 11], sec.E_Pa * sec.Iz_m4, sec.Iz_m4, 1.0),
                ([2, 4, 8, 10], sec.E_Pa * sec.Iy_m4, sec.Iy_m4, -1.0),
            ),
        )
    raise ValueError("exact existing EB reference frame required")


def _plane_parameters(length, rigidity, shear):
    # phi=12EI/(GA_s L^2), a=1/(1+phi). Reject unrepresentable limits.
    phi = 12 * rigidity / shear / length / length
    a = 1 / (1 + phi)
    if not np.isfinite(phi) or phi <= 0 or a <= 0:
        raise ArithmeticError("unrepresentable shear flexibility")
    # b is computed independently to avoid loss of tiny shear flexibility.
    b = phi / (1 + phi)
    return a, b


def _delta(length):
    return np.array([-1.0, -length / 2, 1.0, -length / 2])


def _plane_fields(length, a, b, xi):
    """Exact unloaded static interpolation: v and independent section rotation."""
    if xi == 0:
        return np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])
    if xi == 1:
        return np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])
    delta = _delta(length)
    t = xi
    displacement = np.array([1.0, length * (t - t * t / 2), 0.0, length * t * t / 2])
    displacement += (a * (3 * t * t - 2 * t**3) + b * t) * delta
    rotation = np.array([0.0, 1 - t, 0.0, t]) + 6 * a / length * t * (1 - t) * delta
    return displacement, rotation


@dataclass(frozen=True, slots=True, eq=False)
class TimoshenkoFrame:
    """2D/3D homogeneous shear-flexible frame on existing reference geometry.

    Shear areas are local y (and z), with G supplied explicitly for planar base.
    Spatial G is the existing section G. The base's elastic operator is reused
    for axial/twist terms. These static-exact fields do not solve exact dynamics.
    """

    base: ElasticFrame2D | ElasticFrame3D
    shear_areas_m2: tuple
    G_Pa: float | None = None
    _planes: tuple = field(init=False, repr=False)
    _operator: LinearOperators = field(init=False, repr=False)

    def __post_init__(self):
        length, dim, _, planes = _base_geometry(self.base)
        areas = tuple(_positive(x, "effective shear area") for x in self.shear_areas_m2)
        if len(areas) != dim - 1:
            raise ValueError("one shear area per transverse direction required")
        if dim == 2:
            modulus = _positive(self.G_Pa, "G_Pa")
        else:
            if self.G_Pa is not None:
                raise ValueError("spatial G belongs to existing ElasticSection3D")
            modulus = self.base.section.G_Pa
        original = self.base.linear_operators()
        local = original.stiffness_local.copy()
        records = []
        for (ids, rigidity, inertia, sign), area in zip(planes, areas, strict=True):
            shear = _positive(modulus * area, "shear rigidity")
            a, b = _plane_parameters(length, rigidity, shear)
            # Energy = EI/L*(theta_j-theta_i)^2/2 + k_delta*delta^2/2.
            rot = np.array([0.0, -1.0, 0.0, 1.0])
            delta = _delta(length)
            k_delta = _positive(12 * rigidity * a / length**3, "transverse stiffness")
            signs = np.array([1.0, sign, 1.0, sign])
            block = rigidity / length * np.outer(rot, rot) + k_delta * np.outer(delta, delta)
            local[np.ix_(ids, ids)] = block * np.outer(signs, signs)
            records.append((tuple(ids), inertia, sign, a, b))
        object.__setattr__(self, "shear_areas_m2", areas)
        object.__setattr__(self, "_planes", tuple(records))
        object.__setattr__(self, "_operator", LinearOperators(local, original.global_to_local))

    @property
    def node_dofs(self):
        return self.base.node_dofs

    @property
    def reference_endpoints_m(self):
        return self.base.reference_endpoints_m

    def linear_operators(self):
        return self._operator


def _fields(element, xi):
    """Translation and physical section rotation shape rows in local end order."""
    base = element.base if type(element) is TimoshenkoFrame else element
    length, dim, _, planes = _base_geometry(base)
    n = 6 if dim == 2 else 12
    trans = np.zeros((dim, n))
    rot = np.zeros((1 if dim == 2 else 3, n))
    trans[0, [0, n // 2]] = [1 - xi, xi]
    if dim == 3:
        rot[0, [3, 9]] = [1 - xi, xi]
    for j, (ids, _, _, sign) in enumerate(planes):
        if type(element) is TimoshenkoFrame:
            a, b = element._planes[j][-2:]
            v, theta = _plane_fields(length, a, b, xi)
        else:
            v, theta = _hermite(length, xi)
        signs = np.array([1.0, sign, 1.0, sign])
        trans[j + 1, ids] = v * signs
        rot[0 if dim == 2 else 2 - j, ids] = sign * theta * signs
    return trans, rot


def timoshenko_mass(element, density_kg_m3, *, lumped=False, bending_rotary=True):
    """Integrate actual v and theta fields. Endpoint lumping is explicit."""
    if type(element) is not TimoshenkoFrame:
        raise ValueError("exact TimoshenkoFrame required")
    if type(lumped) is not bool or type(bending_rotary) is not bool:
        raise ValueError("explicit boolean mass choices required")
    rho = _positive(density_kg_m3, "density")
    length, dim, area, planes = _base_geometry(element.base)
    total = _mass_value(rho, area, length)
    moments = [_mass_value(rho, p[2], length) if bending_rotary else 0.0 for p in planes]
    if dim == 3:
        sec = element.base.section
        moments = [_mass_value(rho, sec.Iy_m4 + sec.Iz_m4, length), moments[1], moments[0]]
    n = 6 if dim == 2 else 12
    local = np.zeros((n, n))
    if lumped:
        points, weights = [0.0, 1.0], [0.5, 0.5]
    else:
        x, w = np.polynomial.legendre.leggauss(4)
        points, weights = (x + 1) / 2, w / 2
    for xi, w in zip(points, weights, strict=True):
        v, theta = _fields(element, xi)
        # Row-wise outer products: symmetric by construction.
        for row in v:
            local += (w * total) * np.outer(row, row)
        for inertia, row in zip(moments, theta, strict=True):
            local += (w * inertia) * np.outer(row, row)
    transform = element.linear_operators().global_to_local
    return FrameMass(
        _frozen(local),
        transform,
        _frozen(_congruence(local, transform)),
        total,
        "ENDPOINT_LUMPED" if lumped else "CONSISTENT",
        bending_rotary,
        dim == 3,
    )


@dataclass(frozen=True, slots=True, eq=False)
class MemberLoads:
    """Fixed-direction forces only, linearly varying over full span, interior point forces.

    Load endpoint vectors are N/m; point force vectors N. All are local or all
    global reference components as explicitly selected. Endpoint forces belong
    in the existing NodalLoad API. No follower direction or applied couples.
    """

    element: object
    line_ends: object
    points: tuple = ()
    coordinates: str = "local"
    load_local: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        base = self.element.base if type(self.element) is TimoshenkoFrame else self.element
        length, dim, _, _ = _base_geometry(base)
        if self.coordinates not in ("local", "global"):
            raise ValueError("local or global fixed reference direction required")
        transform = self.element.linear_operators().global_to_local[:dim, :dim]
        line = real_array(self.line_ends, (2, dim))
        if self.coordinates == "global":
            line = line @ transform.T
        points = []
        for x, force in self.points:
            x = exact_real(x, "point xi")
            if not 0 < x < 1:
                raise ValueError("interior point force only; use nodal load at ends")
            force = real_array(force, (dim,))
            if self.coordinates == "global":
                force = transform @ force
            points.append((x, _frozen(force)))
        f = np.zeros(len(self.element.node_dofs) * 2)
        xg, wg = np.polynomial.legendre.leggauss(3)
        for xi, w in zip((xg + 1) / 2, wg / 2, strict=True):
            v, _ = _fields(self.element, xi)
            f += length * w * (v.T @ ((1 - xi) * line[0] + xi * line[1]))
        for xi, force in points:
            f += _fields(self.element, xi)[0].T @ force
        object.__setattr__(self, "line_ends", _frozen(line))
        object.__setattr__(self, "points", tuple(points))
        object.__setattr__(self, "coordinates", "local")
        object.__setattr__(self, "load_local", _frozen(f))

    def member(self, element_id, nodes):
        return LinearMember(element_id, nodes, self.element, self.load_local)

    def end_actions(self, displacement_global):
        op = self.element.linear_operators()
        q = op.global_to_local @ real_array(displacement_global, (op.global_to_local.shape[1],))
        return _frozen(op.stiffness_local @ q - self.load_local)

    def section_resultant(self, end_actions, xi, *, side="right"):
        """Cut on the left free body, tension-positive N; local V, M by equilibrium.

        Section resultants act on the positive-x cut face of the left segment.
        At a point force, side explicitly selects whether it is included.
        Only equilibrium recovery, not an exact within-element loaded displacement.
        """
        x = exact_real(xi, "section xi")
        if not 0 <= x <= 1 or side not in ("left", "right"):
            raise ValueError("section xi in [0,1] and left/right side required")
        base = self.element.base if type(self.element) is TimoshenkoFrame else self.element
        length, dim, _, _ = _base_geometry(base)
        e = real_array(end_actions, (2 * len(self.element.node_dofs),))
        q0, q1 = self.line_ends
        dq = q1 - q0
        integrated = length * (x * q0 + x * x / 2 * dq)
        lever = length**2 * (x * x / 2 * q0 + x**3 / 6 * dq)
        for at, force in self.points:
            if at < x or (at == x and side == "right"):
                integrated += force
                lever += length * (x - at) * force
        force = -e[:dim] - integrated
        if dim == 2:
            moment = -e[2] + length * x * e[1] + lever[1]
            return _frozen(np.r_[force, moment])
        moment = -e[3:6] + np.cross([1.0, 0.0, 0.0], length * x * e[:3] + lever)
        return _frozen(np.r_[force, moment])


def _condensed_beam_energy(element, retained, released, raw, lift, original):
    """Exact known beam energy after rotation elimination, not generic zeroing.

    For a plane with one released rotation, minimize EI/L*(theta_j-theta_i)^2
    plus k_delta*delta^2. With both released, the straight chord has zero energy.
    One free torsional end makes the twist constant. Preserve these exact nulls;
    a rounded Schur subtraction must not invent stiffness in them.
    """
    base = element.base if type(element) is TimoshenkoFrame else element
    length, dim, _, planes = _base_geometry(base)
    result = raw.copy()
    for j, (ids, rigidity, _, sign) in enumerate(planes):
        if not set(ids) & set(released):
            continue
        kept = [i for i in ids if i in retained]
        dst = [retained.index(i) for i in kept]
        if len(kept) == 2:
            block = np.zeros((2, 2))
        else:
            a = element._planes[j][-2] if type(element) is TimoshenkoFrame else 1.0
            coefficient = 12 * rigidity * a / length**3 / (1 + 3 * a)
            # delta when the two rotations are identical to the retained one.
            vector = (
                np.array([-1.0, -sign * length, 1.0])
                if ids[1] in kept
                else np.array([-1.0, 1.0, -sign * length])
            )
            block = coefficient * np.outer(vector, vector)
        result[np.ix_(dst, dst)] = block
    if dim == 3 and set(released) & {3, 9}:
        for i in (3, 9):
            if i in retained:
                result[retained.index(i), retained.index(i)] = 0.0
    # Check the independent energy identity against the actual original operator
    # and lift. This is a new local algebra check, not a global solver tolerance.
    magnitude = abs(lift).T @ abs(original) @ abs(lift)
    bound = 64 * np.finfo(float).eps * len(original) * magnitude
    if (
        not np.isfinite(result).all()
        or not np.isfinite(bound).all()
        or np.any(abs(raw - result) > bound)
    ):
        raise ArithmeticError("condensed energy identity outside roundoff bound")
    return result


@dataclass(frozen=True, slots=True, eq=False)
class StaticReleasedFrame:
    """Perfect local rotational release. No semi-rigid or dynamic condensation.

    The retained local coordinate map is rectangular; original node DOFs stay
    in the global roster. An unowned rotation must be explicitly handled by
    model construction, not regularized or silently removed by this wrapper.
    """

    loads: MemberLoads
    released: tuple[int, ...]
    retained: tuple[int, ...] = field(init=False)
    load_local: np.ndarray = field(init=False, repr=False)
    _operator: LinearOperators = field(init=False, repr=False)
    _lift: np.ndarray = field(init=False, repr=False)
    _particular: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.loads) is not MemberLoads:
            raise ValueError("exact bound MemberLoads required")
        base = self.loads.element
        op = base.linear_operators()
        k, f = op.stiffness_local, self.loads.load_local
        n = len(k)
        permitted = (2, 5) if n == 6 else (3, 4, 5, 9, 10, 11)
        released = tuple(self.released)
        if (
            not released
            or len(set(released)) != len(released)
            or any(type(x) is not int or x not in permitted for x in released)
        ):
            raise ValueError("distinct local rotational release indices required")
        released = tuple(sorted(released))
        retained = tuple(i for i in range(n) if i not in released)
        r, b = list(retained), list(released)
        kbb = k[np.ix_(b, b)]
        kbr = k[np.ix_(b, r)]
        if np.any(np.diag(kbb) <= 0):
            raise ArithmeticError("unresolved released block")
        scale = np.sqrt(np.diag(kbb))
        metric = kbb / scale[:, None] / scale[None, :]
        eig = eigvalsh(metric)
        tol = 64 * np.finfo(float).eps * len(b)
        if not np.isfinite(metric).all() or eig[0] <= tol * eig[-1]:
            raise ArithmeticError("singular or unresolved released block; no regularization")
        factor = cho_factor(metric, lower=True)
        h = -cho_solve(factor, kbr / scale[:, None]) / scale[:, None]
        particular = cho_solve(factor, f[b] / scale) / scale
        lift = np.zeros((n, len(r)))
        lift[r, :] = np.eye(len(r))
        lift[b, :] = h
        shift = np.zeros(n)
        shift[b] = particular
        kc = _condensed_beam_energy(base, retained, released, _congruence(k, lift), lift, k)
        # Work-conjugate force. Equivalent to f_r - K_rb K_bb^-1 f_b.
        fc = lift.T @ f
        object.__setattr__(self, "released", released)
        object.__setattr__(self, "retained", retained)
        object.__setattr__(self, "load_local", _frozen(fc))
        object.__setattr__(self, "_lift", _frozen(lift))
        object.__setattr__(self, "_particular", _frozen(shift))
        object.__setattr__(self, "_operator", LinearOperators(kc, op.global_to_local[r, :]))

    @property
    def node_dofs(self):
        return self.loads.element.node_dofs

    @property
    def reference_endpoints_m(self):
        return self.loads.element.reference_endpoints_m

    def linear_operators(self):
        return self._operator

    def member(self, element_id, nodes):
        return LinearMember(element_id, nodes, self, self.load_local)

    def recover(self, displacement_global):
        op = self._operator
        q_r = op.global_to_local @ real_array(displacement_global, (op.global_to_local.shape[1],))
        q = self._lift @ q_r + self._particular
        k = self.loads.element.linear_operators().stiffness_local
        f = self.loads.load_local
        e = k @ q - f
        b = list(self.released)
        scale = abs(k[b, :]) @ abs(q) + abs(f[b])
        if (
            not np.isfinite(scale).all()
            or (abs(e[b]) > 64 * np.finfo(float).eps * len(k) * scale).any()
        ):
            raise ArithmeticError("released end equilibrium residual")
        return _frozen(q), _frozen(e)
