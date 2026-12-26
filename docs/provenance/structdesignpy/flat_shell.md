# Flat quadrilateral conventions

Use four perimeter-ordered nodes of a planar convex quadrilateral. The first edge defines local x. Its cross product with the edge from corner 1 to 4 defines positive z. A positive pressure acts in that direction. The local y direction completes a right-handed frame. Each corner carries three translations in m and three rotations in rad. At a shared node all six are shared unless the model declares a different connection.

The membrane strain combines the bilinear gradient with four internal strain modes. Minimizing linear plane-stress energy eliminates their amplitudes locally. The rotation of the director is (ry, −rx) in local coordinates. The shear interpolation samples edge tangents at their midpoints. Integration uses two Gauss points in each natural direction. See the [plate reference calculation](../../square-plate.html) and the [Korean edition](../../ko/square-plate.html).

The drilling stabilization penalizes the mismatch between the normal rotation and in-plane spin. Its stiffness multiplier is 0.233 times shear modulus times thickness. The center and point weights are √0.99 and 0.1 before squaring. These are numerical choices with no physical calibration. The plate check constrains drilling and cannot verify joint moment transfer. The [ASDShellQ4 overview](https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/ASDShellQ4.html) gives background on shell concepts. No implementation equivalence is assumed.

Use the [recovery convention](shell_recovery.md). The element is restricted to linear statics. No finite rotation, yielding, interface law or thermal coupling is defined by this check.
