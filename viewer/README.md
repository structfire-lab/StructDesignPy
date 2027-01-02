# SDPy Viewer Basic

Elastic beam, single-bay input and one displacement history. Run in this directory with Python 3.12 or later.

```shell
python -m pip install .
python -m structdesign_view_basic examples/elastic.json input.html
python -m structdesign_view_basic --series examples/displacement.json series.html
python -m structdesign_view_basic --bay examples/bay.json bay.html
python -m unittest discover -s tests
```

For a displacement series, use UX, UY or UZ in mm or m. The bay view displays explicit geometry and loads only.
The example beam uses +X to the right and +Y upwards. Supply explicit units.
Enter one time series in seconds or minutes with strictly increasing times.
Keep the input sign. No resampling, analysis, approval or external data access is performed.
Use a new output path. A marked beam returns 1 and rejected input returns 2.
Use .svg for a plot only. PNG requires the optional png extra.
