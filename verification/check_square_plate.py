"""Verify an elastic flat shell under two finite pressure footprints.
Downward load P is positive, local positive z is up. Use SI and small rotations.
Only hard simply supported bending is covered. See docs/provenance/structdesignpy/flat_shell.md.
"""

import numpy as np

import structdesignpy as sd
from structdesignpy.elements import FlatShellQ4
from structdesignpy.results.shell import shell_response

L, E, NU, T, P = 2.0, 200e9, 0.25, 0.08, 40000.0
D = E * T**3 / (12 * (1 - NU**2))
S = (5 / 6) * E * T / (2 * (1 + NU))
WIDTH = {"uniform": L, "patch": L / 4}


def theory(kind, x, y, limit):
    """Return signed w [m] and Mxx, Myy [N] at physical coordinates."""
    k = np.arange(1, limit + 1, 2) * np.pi / L
    # Navier sine expansion, integrated centered pressure, odd modes only.
    w = WIDTH[kind]
    coef = np.sin(k * L / 2) * np.sinc(k * w / (2 * np.pi))
    load = (4 * P / L**2) * np.outer(coef * np.sin(k * x), coef * np.sin(k * y))
    a, b = (k * k)[:, None], (k * k)[None, :]
    h = load / (a + b) ** 2
    return np.array(
        [
            -np.sum(h / D + load / (S * (a + b))),
            -np.sum(h * (a + NU * b)),
            -np.sum(h * (b + NU * a)),
        ]
    )


def at(i, j):
    return f"n{i}_{j}"


def panel(n, kind):
    """Solve an aligned pressure patch on the square plate."""
    if n % 8 or n < 8:
        raise ValueError("Use a positive multiple of eight for both edges of the patch")
    nodes, bc, els = {}, [], {}
    for j in range(n + 1):
        for i in range(n + 1):
            name = at(i, j)
            nodes[name] = (i * L / n, j * L / n, 0.0)
            fixed = [sd.Dof.UX, sd.Dof.UY, sd.Dof.RZ]
            if i in (0, n) or j in (0, n):
                fixed.append(sd.Dof.UZ)
            if i in (0, n):
                fixed.append(sd.Dof.RX)
            if j in (0, n):
                fixed.append(sd.Dof.RY)
            bc.extend(sd.Support(name, d) for d in fixed)
            if i and j:
                ids = (at(i - 1, j - 1), at(i, j - 1), name, at(i - 1, j))
                el = FlatShellQ4([nodes[p] for p in ids], E, NU, T)
                pressure = None
                width = WIDTH[kind]
                if (
                    width
                    and max(abs(i - 0.5 - n / 2), abs(j - 0.5 - n / 2)) * L / n
                    < width / 2
                ):
                    pressure = el.pressure_load_local(-P / width**2)
                els[i - 1, j - 1] = sd.LinearMember(f"e{i}_{j}", ids, el, pressure)
    model = sd.LinearStaticModel(nodes, list(els.values()), bc)
    eq = sd.LinearAnalysis(model).solve_static([]).equilibrium
    idx = model.dofs.index
    q = eq.displacement_glb
    fixed_ids = set(model.dofs.fixed_dofs)
    net = np.zeros(3)
    for key, (x, y, _) in nodes.items():
        rz, rx, ry = (
            (eq.reaction_glb[idx(key, d)] if idx(key, d) in fixed_ids else 0.0)
            for d in (sd.Dof.UZ, sd.Dof.RX, sd.Dof.RY)
        )
        net += [rz, rx + y * rz, ry - x * rz]
    net -= [P, P * L / 2, -P * L / 2]

    def station(i, j):
        target = np.array([i * L / n, j * L / n])
        values = []
        for a in (i - 1, i):
            for b in (j - 1, j):
                m = els[a, b]
                e = m.element
                resp = shell_response(
                    e, np.array([q[idx(k, d)] for k in m.nodes for d in e.node_dofs])
                )
                xy = resp.positions_m[:, :2]
                p = np.argmin(np.linalg.norm(xy - target, axis=1))
                values.append([*xy[p], *resp.moment_N[p, :2]])
        return q[idx(at(i, j), sd.Dof.UZ)], np.array(values)

    i = n // 2
    j = n // 2
    w, data = station(i, j)
    response = np.array([w, *data[:, 2:].mean(axis=0)])

    def ref(cut):
        disp = theory(kind, i * L / n, L / 2, cut)[0]
        m = np.mean([theory(kind, x, y, cut)[1:] for x, y in data[:, :2]], axis=0)
        return np.array([disp, *m])

    low, high = ref(255), ref(511)
    err = 100 * (response / high - 1)
    row = {
        "load": kind,
        "n": n,
        "x_m": i * L / n,
        "y_m": L / 2,
        "w_mm": w * 1000,
        "ref_mm": high[0] * 1000,
        "Mx_N": response[1],
        "Mx_ref_N": high[1],
        "My_N": response[2],
        "My_ref_N": high[2],
        "w_pct": err[0],
        "Mx_pct": err[1],
        "My_pct": err[2],
        "series_pct": max(abs(low / high - 1)) * 100,
        "Fz_error_N": net[0],
        "Mx_error_Nm": net[1],
        "My_error_Nm": net[2],
    }
    row["balance_ok"] = bool(max(abs(net)) < 1e-4)
    row["series_ok"] = bool(row["series_pct"] < 0.01)
    row["response_ok"] = bool(max(abs(err)) <= 2)
    return row, data


def main():
    for n in (8, 16, 32):
        for kind in WIDTH:
            row, _ = panel(n, kind)
            print(
                kind,
                n,
                "w_mm, w_ref_mm, Mx_N, Mx_ref_N, My_N, My_ref_N",
                *[
                    f"{row[k]:.9g}"
                    for k in ("w_mm", "ref_mm", "Mx_N", "Mx_ref_N", "My_N", "My_ref_N")
                ],
            )
            print(
                "Fz_N, Mx_Nm, My_Nm residuals",
                *[row[k] for k in ("Fz_error_N", "Mx_error_Nm", "My_error_Nm")],
            )
            if not (row["balance_ok"] and row["series_ok"]):
                raise ValueError("Support equilibrium or series check failed")
            if not row["response_ok"]:
                if n == 32:
                    raise ValueError("Finest mesh exceeds the example limit")
                print("Coarse mesh exceeds 2 percent in at least one response")


if __name__ == "__main__":
    main()
