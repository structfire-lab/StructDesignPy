# Steel with a yield plateau

`fiber.SteelTrilinearKinematic(E_Pa, yield_Pa, hardening_strain, tangent_Pa)` follows the elastic line to the yield stress f_y, a plateau to the strain ε_h = `hardening_strain` and then a line of slope E_t = `tangent_Pa`, with 0 < E_t < E and ε_h ≥ f_y/E.

```python
from structdesignpy import fiber

E, fy = 205e9, 235e6
steel = fiber.SteelTrilinearKinematic(E, fy, 10 * fy / E, 0.02 * E)
```

ECCS uses this curve for frames, with ε_h = 10 f_y/E and E_t = 0.02 E (Vogel, *Stahlbau* 54 (1985), Fig. 17). The yield stress only shows the call. There are no default values.

## Reversed loading

These equations are derived here. The state holds the plastic strain ε_p, a backstress α and the accumulated plastic strain a. Yielding starts when q = |E (ε − ε_p) − α| − f_y is positive. The plateau has L = ε_h − f_y/E − a of plastic strain left, at least zero. The plastic step is

    Δ = min(q/E, L) + max(q − E L, 0) / (E + H),   H = E E_t / (E − E_t)

Only the second part adds H times its size to α. The tangent is zero on the plateau and E_t after it. The elastic range stays 2 f_y wide.

Plastic strain of both directions uses up the plateau. This is a choice of the implementation, so a reversed fiber may harden earlier than steel does. The law has no curved transition after a reversal. Use `SteelMenegottoPinto` where this matters.

A repeated strain keeps the history and has the elastic stiffness, also on the plateau.

## Step size

The slope changes abruptly at yield and at the start of hardening, and it is zero in between. The local iteration of a force-based member can then stop with `LOCAL_LINE_SEARCH_EXHAUSTED`. The accepted steps stay valid. Continue from the last one with a smaller step. A smaller step is not certain to pass, and a stop is not a structural capacity.

One case was followed in detail: a portal of H 350×350×12×19 with 900 kN on one column and 720 kN on the other. Steps of 10 mm stopped before a sway of 60 mm, steps of 5 and 2.5 mm reached every target. No accepted section had all its fibers on the plateau, neither before the stop nor at 60 mm. Sections without stiffness appeared only in trial states inside the iteration. The iteration stopped at a point where no shorter step reduced the error. The peak loads of four grids and of steps of 10 mm, divided after a stop, and 2.5 mm agreed within 0.04 %.

## Checks

Run verification/check_steel_plateau.py with the installed package. It compares the monotonic curve, both kinds of reversal and the moment of a rectangular section with formulas, the limits with `SteelBilinearKinematic`, and the tangent with difference quotients. A cantilever is pushed through the plateau and back with its base moment in equilibrium. No test of steel was compared.
