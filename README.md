# StructDesignPy

StructDesignPy is a Python structural analysis engine for building frames at ambient temperature. It provides the structural foundation for FireDesignPy.

## Python distribution

The distribution and its primary Python import both use `structdesignpy`. The package includes common structural data, materials, sections, elements, assembly, constraints, solvers, dynamics and results. Dynamics is part of this distribution.

The ambient engine can be installed independently of FireDesignPy. Each release will identify the supported features and the limits of its verification examples.

## Static plate verification

See [Chapter 13](docs/square-plate.html) and [section deformation output](docs/section_deformations.md). The plate supports static loading only. Pair StructDesignPy rc10 with FireDesignPy rc6. Use a separate environment for rc9 with FireDesignPy rc5.

## Installation

This checkout contains the 0.1.0rc10 candidate. To run its examples, use a clean
environment with Python 3.12 or later and install from the repository root.
FireDesignPy 0.1.0rc4 requires StructDesignPy 0.1.0rc8. Keep that pair in a separate environment.

Spatial frame nodes in this candidate have three translations and three rotations.
Saint-Venant torsion remains available. The experimental seventh coordinate,
associated elements and mixed session from rc8 have been removed. Models using
those interfaces cannot be migrated by dropping a coordinate. Reassess their
kinematics and boundary conditions before using a six-coordinate model.

```console
python -m pip install .
python -m pip check
```

## Getting started

Run **python -I examples/ambient.py** from this checkout after installation.
The three independent checks give 8192 mm² for a sharp-cornered H section,
a stress reversal from +235 to −235 MPa and a tip displacement of −0.625778 mm.

| Capability | Check | Limit |
|---|---|---|
| Static Q4 plates | Strip bending, support reactions and square plate series | Linear elastic, no plate inertia or connection model |
| Six-coordinate frames | Elastic torsion, bending and end reactions | No seventh coordinate |
| H sections and material history | Area, yield plateau, reversal | A zero tangent can stop force control |
| Rigid floors and spectra | Signed modal drift followed by SRSS or CQC | Linear response, no design acceptance |

[Changes and migration](CHANGELOG.md) · [Spectrum example](docs/spectrum.html) · [한국어 예제](docs/ko/spectrum.html)

## Installation checks

Check the installed version and the optional
force-based frame interface.

```python
from importlib.metadata import version

from structdesignpy.fiber import ForceBasedFiberFrame2D

assert version("structdesignpy") == "0.1.0rc10"
```

The force-based element is an explicit option for ambient planar models.
Loading histories, localization and convergence require case-specific review.
This import check does not establish structural capacity or design suitability.

## What the example checks

The following check uses the ambient planar force-based element in 0.1.0rc10.

```python
from math import isclose
from structdesignpy.verification import cantilever

case = cantilever()
assert isclose(case["tip_UY_m"], case["theory_tip_UY_m"], rel_tol=1e-10)
assert isclose(case["base_UY_N"], 2400.0, rel_tol=1e-10)
assert isclose(case["base_RZ_Nm"], 6400.0, rel_tol=1e-10)
```

This elastic check covers one cantilever, its reactions and its tip displacement.
It does not establish accuracy for nonlinear response, spatial warping or fire.
Some installed modules implement research formulations or support other
modules internally. In source comments, “private” describes an internal
interface. It does not change the license or imply confidentiality.

## Standalone viewer

Use [SDPy Viewer Basic](viewer/basic/README.md) to inspect an elastic beam input, a single 3D bay or a displacement history offline.
Install it from this checkout in its own Python 3.12 environment. It runs independently of the solver.
The supplied examples use synthetic data.

## Theory Guide

Browse the [Theory Guide](https://structfire-lab.github.io/StructDesignPy/index.html) or open the corresponding HTML file in your checkout.
[한국어 이론 매뉴얼](https://structfire-lab.github.io/StructDesignPy/ko/index.html) · [한국어 검산 목록](https://structfire-lab.github.io/StructDesignPy/ko/verification.html)

Each equation includes local symbol definitions, units and source links.
Use the language link to switch between English and Korean at the same section.
To check links, notation, references and examples across the two editions, run
`python -I -B verification/check_languages.py` from the repository root.
Use the [verification index](https://structfire-lab.github.io/StructDesignPy/verification.html) to find its chapter check. The appendix records the
example environment and links to the corresponding source revision.

To run the examples, use the matching installed wheel from a clean
environment. From the repository root, run
`python -I -B verification/check_theory.py`. The same check runs during
the package check for pull requests from this repository.

The checker extracts the Python examples from the local HTML and runs them
as code. Use a trusted checkout. Review changes to the examples and their
citations before updating the corresponding entries in `verification/theory.json`.
The SHA-256 fields cover the UTF-8 example, the JSON-encoded source notes
and references, and the JSON-encoded equations and symbol keys extracted
by `inspect_topic`. Review the meanings and units before changing the hashes.

## License and scope

The original engine code is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The full text is included in the distribution. Dependencies retain their own licenses.
This license does not grant rights to third-party standards, publications, or
experimental datasets. Private validation records and external solver outputs
are excluded.

This release candidate is intended for research and evaluation. Formal validation
is unassigned and production use is on hold. Independent engineering review is
required before any design use.
