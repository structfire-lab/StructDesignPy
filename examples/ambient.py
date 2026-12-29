from structdesignpy import (
    Dof, ElasticFrame2D, LinearAnalysis, LinearMember,
    LinearStaticModel, NodalLoad, Support,
)

# A horizontal 2 m cantilever under a downward tip force.
beam = ElasticFrame2D((0, 0), (2, 0), 200e9, 0.01, 8e-5)
model = LinearStaticModel(("A", "B"), [LinearMember("AB", ("A", "B"), beam)],
    [Support("A", d) for d in beam.node_dofs])
result = LinearAnalysis(model).solve_static([NodalLoad("B", Dof.UY, -3000)])
u = result.equilibrium.displacement_glb[model.dofs.index("B", Dof.UY)]
assert abs(u + 0.0005) < 1e-12
print(f"UY = {1000*u:.3f} mm")
