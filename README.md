# StructDesignPy

StructDesignPy is a Python structural analysis engine for building frames at ambient temperature. It provides the structural foundation for [FireDesignPy](https://github.com/structfire-lab/FireDesignPy).

## Python distribution candidate

The distribution and its primary Python import both use `structdesignpy`. The proposed package includes common structural data, materials, sections, elements, assembly, constraints, solvers, dynamics and results. Dynamics is part of this distribution.

The ambient engine can be installed independently of FireDesignPy. Each release will identify the supported features and the limits of its verification examples.

## Installation checks

Use a new Python 3.12 environment with the reviewed wheel, NumPy and SciPy.
Run `python -m pip check` and check the installed version and the optional
force-based frame interface.

```python
from importlib.metadata import version

from structdesignpy.fiber import ForceBasedFiberFrame2D

assert version("structdesignpy") == "0.1.0rc7"
```

The force-based element is an explicit option for ambient planar models.
Loading histories, localization and convergence require case-specific review.
This import check does not establish structural capacity or design suitability.

## Source and review status

The proposed license for the engine source in this private review is
[Apache License 2.0](LICENSE). The license text and distribution metadata are
staged for review. Confirm ownership, third-party permissions and applicable
notices before merging or publishing this candidate. The review excludes
experimental datasets, private validation records and external solver outputs.

Python 3.12 or later is required. The package carries a private classifier.
No release has been published from this candidate. Experimental validation
is unassigned and production use is on hold. Independent engineering review is
required before any design use.
