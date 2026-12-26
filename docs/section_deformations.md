# Reading strain and curvature

Use `structdesignpy.results.section_deformations.section_deformations(model, state, element_id)` on a solver-accepted state of the same spatial model. The member must be a corotational fiber element or an XY force-based fiber adapter. Trial poses, unrelated models, missing histories and unsupported members are rejected. No constitutive update is performed.

The sign convention follows the member's local axes from its first node to its second. Station positions ξ are dimensionless on [0, 1]. The axial fiber strain due to deformation is

    ε(y,z) = ε₀ + κy z − κz y

Here ε and ε₀ are dimensionless tensile-positive fiber and reference-axis strains, κy and κz are curvatures about local y and z in m⁻¹, and y and z are the fiber coordinates in m. The XY element has κy = 0. These are kinematic quantities. They do not specify stress, temperature, or residual strain. The force-based branch uses stored section data. The displacement-based branch uses the accepted pose and station interpolation.

Run the installed-package checks from the source tree with

    python -I -m pytest verification/check_section_deformations.py verification/check_section_history.py

The checks include elastic bending about both local axes, load reversal of member orientation, distributed loading and rejection of inconsistent states.
