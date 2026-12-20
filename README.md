# StructDesignPy

StructDesignPy is a Python structural analysis engine for building frames at ambient temperature. It provides the structural foundation for [FireDesignPy](https://github.com/structfire-lab/FireDesignPy).

## Python distribution candidate

The distribution and its primary Python import both use `structdesignpy`. The proposed package includes common structural data, materials, sections, elements, assembly, constraints, solvers, dynamics and results. Dynamics is part of this distribution.

The ambient engine can be installed independently of FireDesignPy. Each release will identify the supported features and the limits of its verification examples.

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
