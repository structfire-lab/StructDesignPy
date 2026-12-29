# Changes

## 0.1.0rc11

Linear planar and spatial frames, trusses, axial and rotational springs, H-section geometry and free vibration.

Four-node plates, stress recovery, nonlinear material and member paths, joints and spectrum workflows are excluded. Existing rc10 plate projects need the previous environment. H-section geometry remains available without a material binding.

Added a four-node single-bay example with three two-node frame members, load reversal and support checks.

Viewer Basic is an optional source-only tool. It is outside the solver distribution.

This is a breaking scope change. Never ignore unsupported inputs when migrating models. Earlier changes are available in the [previous changelog](https://github.com/structfire-lab/StructDesignPy/blob/35ca64b19e1f85648825373bf375c03ce51294ba/CHANGELOG.md).
