"""Uniform loading of a 4 m propped cantilever, in SI units."""

import structdesignpy as sd
from structdesignpy.sections import rectangle_properties

shape = rectangle_properties(0.30, 0.15)
beam = sd.ElasticFrame2D((0, 0), (4, 0), 200e9, shape.area_m2, shape.Iz_m4)
member = sd.LinearMember("AB", ("A", "B"), beam, beam.uniform_load_local(0, -2000), hinge_j=True)
fixed = [sd.Support("A", dof) for dof in beam.node_dofs]
# B's joint rotation is unused after the member release. Its axial translation is free.
supports = [*fixed, sd.Support("B", sd.Dof.UY), sd.Support("B", sd.Dof.RZ)]
model = sd.LinearStaticModel(member.nodes, [member], supports)
actions = sd.LinearAnalysis(model).solve_static().element_end_actions["AB"]
print(f"Vertical reactions (N) = {actions[1]:.2f}, {actions[4]:.2f}")
print(f"End moments (N m) = {actions[2]:.2f}, {actions[5]:.2f}")
