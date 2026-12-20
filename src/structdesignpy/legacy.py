"""Temporary bindings for migrating trusted pre-consolidation SDPy archives."""

import sys
from contextlib import contextmanager
from importlib import import_module

# The historic package roster is intentionally finite. Never guess a moved locator.
_PATHS = {
    "": "",
    "_immutable": "core._immutable",
    "assembly": "assembly",
    "assembly.assembler": "assembly.assembler",
    "assembly.csr": "assembly.csr",
    "assembly.element_group": "assembly.element_group",
    "assembly.mass_assembly": "assembly.mass_assembly",
    "core": "core",
    "core.element_inputs": "core.element_inputs",
    "core.errors": "core.errors",
    "domain": "core",
    "domain.constraints": "constraints.affine",
    "domain.dof": "core.dof",
    "domain.node_geometry": "core.node_geometry",
    "domain.rigid_link": "constraints.rigid_link",
    "domain.warping_owner": "constraints.warping_owner",
    "elements": "elements",
    "elements.alpha_connection": "elements.alpha_connection",
    "elements.alpha_stability": "elements.alpha_stability",
    "elements.bowing_continuation": "elements.bowing_continuation",
    "elements.corotational3d": "elements.corotational3d",
    "elements.elastic_bowing": "elements.elastic_bowing",
    "elements.element_mass": "elements.element_mass",
    "elements.fd101_bending": "elements.fd101_bending",
    "elements.fiber_alpha": "elements.fiber_alpha",
    "elements.fiber_alpha_assumed": "elements.fiber_alpha_assumed",
    "elements.fiber_alpha_compatible": "elements.fiber_alpha_compatible",
    "elements.fiber_alpha_load": "elements.fiber_alpha_load",
    "elements.fiber_bowing": "elements.fiber_bowing",
    "elements.fiber_bowing_load": "elements.fiber_bowing_load",
    "elements.fiber_corotational": "elements.fiber_corotational",
    "elements.fiber_corotational_research": "elements.fiber_corotational_research",
    "elements.fiber_force_based": "elements.fiber_force_based",
    "elements.fiber_history": "elements.fiber_history",
    "elements.fiber_station": "elements.fiber_station",
    "elements.fiber_warping": "elements.fiber_warping",
    "elements.frame2d": "elements.frame2d",
    "elements.frame3d": "elements.frame3d",
    "elements.linear": "elements.linear",
    "elements.linear_extensions": "elements.linear_extensions",
    "elements.partial_bending": "elements.partial_bending",
    "elements.spatial": "elements.spatial",
    "elements.spring": "elements.spring",
    "elements.stateful": "elements.stateful",
    "elements.truss": "elements.truss",
    "elements.twist_warping": "elements.twist_warping",
    "elements.warping_connection": "elements.warping_connection",
    "elements.warping_continuity_contract": "elements.warping_continuity_contract",
    "kinematics": "core.kinematics",
    "kinematics.rigid_link": "core.kinematics.rigid_link",
    "kinematics.spatial": "core.kinematics.spatial",
    "materials": "materials",
    "materials.ambient": "materials.ambient",
    "materials.axial_bond": "materials.axial_bond",
    "materials.concrete_tension": "materials.concrete_tension",
    "materials.kent_scott_park": "materials.kent_scott_park",
    "materials.menegotto_pinto": "materials.menegotto_pinto",
    "materials.plasticity": "materials.plasticity",
    "sections": "sections",
    "sections.alpha_field": "sections.alpha_field",
    "sections.ambient_fiber": "sections.ambient_fiber",
    "sections.fd101_group_section": "sections.fd101_group_section",
    "sections.fiber_geometry": "sections.fiber_geometry",
    "sections.station_binding": "sections.station_binding",
    "solve": "solvers",
    "solve._portable_residual": "solvers._portable_residual",
    "solve.ambient_session": "solvers.ambient_session",
    "solve.axial_bearing": "solvers.axial_bearing",
    "solve.buckling": "solvers.buckling",
    "solve.continuation_border": "solvers.continuation_border",
    "solve.eigenproblem": "solvers.eigenproblem",
    "solve.linear_static": "solvers.linear_static",
    "solve.mixed": "solvers.mixed",
    "solve.mixed.adapter": "solvers.mixed.adapter",
    "solve.mixed.admission": "solvers.mixed.admission",
    "solve.mixed.coordinate_graph": "solvers.mixed.coordinate_graph",
    "solve.mixed.finite_constraint_chart": "solvers.mixed.finite_constraint_chart",
    "solve.mixed.member_load": "solvers.mixed.member_load",
    "solve.mixed.mixed_coordinates": "solvers.mixed.mixed_coordinates",
    "solve.mixed.publication": "solvers.mixed.publication",
    "solve.mixed.reactions": "solvers.mixed.reactions",
    "solve.mixed.request": "solvers.mixed.request",
    "solve.mixed.results": "solvers.mixed.results",
    "solve.mixed.sparse_block_session": "solvers.mixed.sparse_block_session",
    "solve.mixed.sparse_constraints": "solvers.mixed.sparse_constraints",
    "solve.mixed.sparse_newton": "solvers.mixed.sparse_newton",
    "solve.mixed.twist_rate_load": "solvers.mixed.twist_rate_load",
    "solve.partial_column": "solvers.partial_column",
    "solve.partial_interaction": "solvers.partial_interaction",
    "solve.refined_equilibrium": "solvers.refined_equilibrium",
    "solve.rigid_result": "results.rigid_result",
    "solve.sparse_equilibrium": "solvers.sparse_equilibrium",
    "solve.spatial_control": "solvers.spatial_control",
    "solve.spatial_load_path": "solvers.spatial_load_path",
    "solve.spatial_nonlinear": "solvers.spatial_nonlinear",
}


@contextmanager
def legacy_imports():
    """Expose historical module paths in a dedicated single-threaded migration process.

    This affects the process-wide module cache. It does not make unpickling untrusted
    data safe. Old bindings must be vacant, including when entering a nested context.
    """
    for name in tuple(sys.modules):
        if name.partition(".")[0] in {"structfempy", "structdynpy"}:
            raise RuntimeError(f"Historical module already present: {name}")
    aliases = {
        ("structfempy." + old).rstrip("."): import_module(
            ("structdesignpy." + new).rstrip(".")
        )
        for old, new in _PATHS.items()
    }
    for suffix in ("", ".linear_dynamics", ".modal", ".rayleigh", ".spectrum"):
        aliases["structdynpy" + suffix] = import_module(
            "structdesignpy.dynamics" + suffix
        )
    try:
        sys.modules.update(aliases)
        yield
    finally:
        for name, module in aliases.items():
            if sys.modules.get(name) is module:
                del sys.modules[name]
