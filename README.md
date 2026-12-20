# StructDesignPy

StructDesignPy is a Python structural analysis engine for building frames at ambient temperature. It provides the structural foundation for FireDesignPy.

## Python distribution

The distribution and its primary Python import both use `structdesignpy`. The package includes common structural data, materials, sections, elements, assembly, constraints, solvers, dynamics and results. Dynamics is part of this distribution.

The ambient engine can be installed independently of FireDesignPy. Each release will identify the supported features and the limits of its verification examples.

## Installation

Use a clean environment with Python 3.12 or later.

```console
python -m pip install "structdesignpy==0.1.0rc7"
python -m pip check
```

## Installation checks

Check the installed version and the optional
force-based frame interface.

```python
from importlib.metadata import version

from structdesignpy.fiber import ForceBasedFiberFrame2D

assert version("structdesignpy") == "0.1.0rc7"
```

The force-based element is an explicit option for ambient planar models.
Loading histories, localization and convergence require case-specific review.
This import check does not establish structural capacity or design suitability.

## License and scope

The original engine code is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The full text is included in the distribution. Dependencies retain their own licenses.
This license does not grant rights to third-party standards, publications, or
experimental datasets. Private validation records and external solver outputs
are excluded.

This release candidate is intended for research and evaluation. Formal validation
is unassigned and production use is on hold. Independent engineering review is
required before any design use.
