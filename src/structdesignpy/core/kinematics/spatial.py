"""D1 reference-local kinematics and left-spatial SO(3) pose updates."""

import math
from dataclasses import dataclass

import numpy as np

from ...elements.frame3d import ORIENTATION_SIN_MIN, basis_from_xz, norm3, unit, vector3


@dataclass(frozen=True, slots=True)
class NodePose3D:
    """Immutable position and active orientation; trial increments never mutate parent."""

    reference_position_m: tuple
    rotation_rows: tuple
    displacement_m: tuple = (0.0, 0.0, 0.0)

    @classmethod
    def initial(cls, position_m):
        return cls(tuple(vector3(position_m)), tuple(tuple(row) for row in np.eye(3)))

    def __post_init__(self):
        reference = vector3(self.reference_position_m)
        displacement = vector3(self.displacement_m)
        r = np.asarray(self.rotation_rows, dtype=float)
        if (
            r.shape != (3, 3)
            or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), rtol=0.0, atol=1e-12)
            or abs(np.linalg.det(r) - 1.0) > 1e-12
        ):
            raise ValueError("proper rotation matrix required")
        object.__setattr__(self, "reference_position_m", tuple(reference))
        object.__setattr__(self, "displacement_m", tuple(displacement))
        object.__setattr__(self, "rotation_rows", tuple(tuple(row) for row in r))

    @property
    def position_m(self):
        return tuple(
            x + u
            for x, u in zip(
                self.reference_position_m,
                self.displacement_m,
                strict=True,
            )
        )

    @property
    def rotation(self):
        return np.array(self.rotation_rows)

    def trial(self, translation_m, spatial_rotation_rad):
        displacement = np.array(self.displacement_m) + vector3(translation_m)
        delta = vector3(spatial_rotation_rad)
        if norm3(delta) >= math.pi:
            raise ValueError("rotation increment at or beyond pi unsupported")
        from scipy.spatial.transform import Rotation

        r = Rotation.from_rotvec(delta).as_matrix() @ self.rotation
        return NodePose3D(
            self.reference_position_m, tuple(tuple(row) for row in r), tuple(displacement)
        )


def _use_reference_chord_increment(frame, chord):
    """Select equivalent arithmetic, not a kinematic acceptance threshold."""
    return norm3(chord) >= 0.5 * frame.length_m


def corotating_kinematics(frame, pose_i, pose_j):
    """Objective chord/director kinematics only; no force, tangent or Newton solve.

    The projected mean transported reference z defines roll. An invalid director
    is rejected; no mid-iteration fallback axis. End relative rotations use
    the principal SO(3) chart, with the pi branch excluded.
    """
    if pose_i.reference_position_m != frame.origin_m or pose_j.reference_position_m != frame.end_m:
        raise ValueError("pose reference positions must match the element endpoints")
    reference = np.asarray(frame.reference_chord_m)
    relative_displacement = np.array(pose_j.displacement_m) - pose_i.displacement_m
    chord = reference + relative_displacement
    q0 = frame.basis
    # Origin: equivalent reference-local chart; avoid order-one cancellation
    # in the relative end rotations. Keep the independent SciPy SO(3) log.
    identity = np.eye(3)
    local_rotations = [
        identity + q0 @ (pose.rotation - identity) @ q0.T for pose in (pose_i, pose_j)
    ]
    director = 0.5 * (local_rotations[0][:, 2] + local_rotations[1][:, 2])
    if norm3(director) <= ORIENTATION_SIN_MIN:
        raise ValueError("cancelled corotating director")
    if _use_reference_chord_increment(frame, chord):
        local_chord = np.array([frame.length_m, 0.0, 0.0]) + q0 @ relative_displacement
    else:
        # Near collapse, transform the already small physical chord directly.
        local_chord = q0 @ chord
    # Preserve rejection of a collapsed physical chord.
    unit(chord)
    local_basis = basis_from_xz(local_chord, director)
    from scipy.spatial.transform import Rotation

    end_rotations = []
    for rotation in local_rotations:
        relative = Rotation.from_matrix(local_basis @ rotation).as_rotvec()
        if math.pi - norm3(relative) <= ORIENTATION_SIN_MIN:
            raise ValueError("relative rotation near pi unsupported")
        end_rotations.append(relative)
    q = local_basis @ q0
    # Use the difference of squared lengths without subtracting nearby lengths.
    extension = np.dot(relative_displacement, 2 * reference + relative_displacement) / (
        norm3(chord) + frame.length_m
    )
    return q, extension, np.array(end_rotations)
