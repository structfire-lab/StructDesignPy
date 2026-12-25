# H sections from dimensions

`sections.shapes.h_shape` divides a doubly symmetric H into fibers. It gives geometry only. It knows no design standard, no local buckling and no stresses from rolling or welding.

```python
from structdesignpy import fiber
from structdesignpy.sections.shapes import h_shape

steel = fiber.SteelMenegottoPinto(205e9, 355e6, 0.01)
shape = h_shape(0.400, 0.200, 0.008, 0.013, fillet_m=0.016)
section = shape.section(steel=steel)
```

The strength only shows the call. Lengths are in m. `shape.exact["steel"]` holds the area and moments of the outline and `shape.fiber_properties("steel")` the sums over the fibers.

## Axes and grid

The depth lies along the local y axis and the width along z, from the centroid. A planar member in the XY plane bends over the depth, and `Iz_m4` belongs to this bending.

- `rows` divides the depth. Flanges and web get equal rows not higher than depth / rows, with cuts at their own edges and on the axis of symmetry.
- `columns` divides the width in the same way, for members in space. `columns=None` puts all fibers at z = 0, as planar force-based members require.
- `section(plane="depth")` or `section(plane="width")` projects a shape with columns for planar members. The second gives bending about the weak axis.

## Equations

These follow from the geometry.

- A row of height d and area A lacks its own second moment A d²/12. Area and centroid are exact.
- With a cut on the axis of symmetry, Σ A |y| is the exact plastic modulus b t_f (h − t_f) + t_w (h − 2 t_f)²/4 for any number of rows.
- The area between a quarter circle of radius r and its two tangents is (1 − π/4) r². Its centroid lies r (10 − 3π)/(12 − 3π) from each tangent. Let A and e be that area and centroid distance. Subtracting the quarter disk from the square gives the second moment (1 − 5π/16) r⁴ about a tangent. The centroidal value I_c = (1 − 5π/16) r⁴ − A e² is included once per fillet on each axis in `exact`. Each fillet remains one point fiber, so `fiber_properties` and section integration omit I_c.

## Number of rows

H 400×200×8×13 without fillets, Menegotto–Pinto steel with 205 GPa, 355 MPa and 1 % hardening. The axial force is constant and the curvature grows in 60 steps to 0.15 over the dimension in the plane of bending. The table gives the largest difference of the moment from a grid of 400, in percent of the peak moment, for the worst of the axial forces 0, 0.2 and 0.4 of the squash load.

| Rows and columns | 10 | 20 | 40 | 80 |
|---|---|---|---|---|
| Strong axis | 0.17 | 0.07 | 0.02 | 0.01 |
| Weak axis | 0.68 | 0.32 | 0.33 | 0.07 |

The default is 40 rows. The study covers one section and constant axial force. It does not replace a check of the grid for other shapes or load histories.

## Checks

Run verification/check_h_shape.py with the installed package. It compares the properties, the plastic modulus, the elastic section forces, the moment with an elastic core and an elastic cantilever with formulas, repeats the 40-row column of the table, and rejects dimensions that do not fit.
