# StructDesignPy

Model planar and spatial frames, trusses and springs in Python. Compute linear static response and free vibration with StructDesignPy.

[Framework](https://structfire-lab.github.io/StructDesignPy/overview.html) · [User manual](https://structfire-lab.github.io/StructDesignPy/) · [Theory](https://structfire-lab.github.io/StructDesignPy/theory.html)

[프로그램 구성](https://structfire-lab.github.io/StructDesignPy/ko/overview.html) · [사용 매뉴얼](https://structfire-lab.github.io/StructDesignPy/ko/) · [이론 매뉴얼](https://structfire-lab.github.io/StructDesignPy/ko/theory.html)

[![FireDesignPy and StructDesignPy package diagram](docs/packages.svg)](https://structfire-lab.github.io/StructDesignPy/overview.html#packages)

## Install 0.1.0rc11

Use Python 3.12 in a clean virtual environment.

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

The examples are synthetic. They provide no design or fire resistance approval.

## Offline viewer

Manual beam and single-bay inputs, plus a displacement series.
[Viewer Basic](viewer/basic/README.md) installs separately from its own source directory.
It reads the supplied values and does not solve a model. PNG export requires Pillow.
