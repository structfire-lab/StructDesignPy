# StructDesignPy

Linear planar and spatial frames, trusses, axial and rotational springs, H-section geometry and free vibration.

## Install

Use Python 3.12 in a clean virtual environment. Plates, nonlinear elements and response spectra are outside this release. Keep existing projects in their original environment.

~~~sh
python -m pip install "structdesignpy==0.1.0rc11"
python -m pip check
~~~

## Run examples from the source tree

Run the following commands from the root of the matching source checkout.

~~~sh
python -m pip install ".[test]"
python examples/ambient.py
python examples/bay.py
python -m pytest -q verification
python -I verification/check_docs.py
~~~

[User manual](docs/index.html) · [Theory](docs/theory.html) · [한국어 매뉴얼](docs/ko/index.html)

The examples are synthetic. They provide no design or fire resistance approval.

## Offline viewer

Manual beam and single-bay inputs, plus a displacement series.
[Viewer Basic](viewer/basic/README.md) installs separately from its own source directory.
It reads the supplied values and does not solve a model. PNG export requires Pillow.
