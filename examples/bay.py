"""Single manual bay, SI. No optional viewer or FireDesignPy needed."""
from math import isclose

import structdesignpy as sd

D = sd.Dof
h, span = 3.0, 4.0
E, A, P = 200e9, 0.01, 12000.0
nodes = {"A": (0, 0, 0), "B": (span, 0, 0), "C": (0, 0, h), "D": (span, 0, h)}
section = sd.ElasticSection3D(E, 80e9, A, 8e-5, 1.6e-4, 3e-5)
supports = [sd.Support(n, d) for n in "AB" for d in D]


def check(reverse, dof, load):
    """Return C and D motions in global DOF order after a force balance check."""
    members = []
    for name in ("AC", "BD", "CD"):
        i, j = name[::-1] if reverse else name
        axis = (0, 0, 1) if name == "CD" else (1, 0, 0)
        frame = sd.ReferenceFrame3D.from_endpoints(nodes[i], nodes[j], axis)
        members.append(sd.LinearMember(name, (i, j), sd.ElasticFrame3D(frame, section)))
    model = sd.LinearStaticModel(tuple(nodes), members, supports)
    result = sd.LinearAnalysis(model).solve_static(
        [sd.NodalLoad(n, dof, load) for n in "CD"]
    ).equilibrium
    ux = result.displacement_glb
    reactions = result.reaction_glb

    def value(a, n, d):
        return float(a[model.dofs.index(n, d)])

    def close(actual, expected):
        assert isclose(actual, expected, abs_tol=1e-7, rel_tol=1e-10), (actual, expected)

    for d in (D.UX, D.UY, D.UZ):
        close(sum(value(reactions, n, d) for n in "AB"), -2 * load if d == dof else 0)
    my = sum(value(reactions, n, D.RY) for n in "AB") - span * value(reactions, "B", D.UZ)
    close(my, -2 * h * load if dof == D.UX else span * load)
    if dof == D.UZ:
        for n in "CD":
            assert abs(value(ux, n, D.UZ) - load * h / (E * A)) < 1e-14
    return tuple(value(ux, n, d) for n in "CD" for d in D)



if __name__ == "__main__":
    for direction in (D.UZ, D.UX):
        result = check(False, direction, -P)
        print(f"{direction.name} load per top node = {-P / 1000:g} kN")
        print(f"C: UX = {result[0]*1000:.6f} mm, UZ = {result[2]*1000:.6f} mm")
