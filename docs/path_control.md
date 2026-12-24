# Static path control

The prescribed displacement is a free, retained Cartesian translation. A control equation supplements the projected equilibrium equations. The unknowns are the increments in independent coordinates and a load factor. The last column contains the negative reference load direction. The last row is the gradient of the control equation.

The displacement predictor uses the current tangent. An unusable elastic trial outside the element range can fall back to the previous point. The material path preserves its history and error checks. Arc length uses a separate predictor and orientation check.

If the componentwise residual check rejects the arc-length direction, its error is estimated with one more solve of the same factors. The direction is used unchanged if the largest estimated error is at most 1e-8 of the largest scaled entry. Smaller entries then have no relative accuracy, which is acceptable because the direction only starts the corrections and is never a result. Equilibrium, the arc equation, orientation and every correction keep their own checks. Nonfinite values, singular systems and small pivots stop the path without a second check.

The scaled equilibrium 2-norm must be at most 1e-9, and the absolute control error at most 1e-10. See [Chapter 8](assembly.html#convergence) for reference scales. A converged point still undergoes the bordered factorization and pivot check with a zero right side. No extra displacement is applied at that point.

If a componentwise linear residual check rejects a solve and the last row has exactly one nonzero coefficient, the solver sets that coordinate from the last equation and checks the entire scaled system again. Singular pivots and multi-term control rows cannot use this adjustment.

A row whose terms all lie below 1000 n eps of the largest scaled unknown, with n equations and eps = 2.2e-16, holds rounding only. The sway equation of a symmetric frame under equal column loads is an example. Its residual is compared with the largest unknown instead of its own terms, with the same factor 64 n eps, after Arioli, Demmel and Duff (1989), [doi:10.1137/0610013](https://doi.org/10.1137/0610013). A displacement, or a separate structure, that is smaller than this threshold relative to the largest unknown has no relative accuracy. This rule applies to every sparse solve, static analysis included. verification/check_rounding_rows.py covers it.

A failed target leaves the previously accepted prefix available. Inspect the returned status, failure reason and last accepted point. A correction limit or exhausted line search is a numerical stop. It does not establish a structural capacity.

Run verification/check_path_control.py with the installed package to exercise elastic reversal, a rejected target, replay from the origin, arc-length loading, pivot rejection and the single-coordinate check. verification/check_arc_direction.py covers the arc-length direction beyond the limit points of the Lee frame.
