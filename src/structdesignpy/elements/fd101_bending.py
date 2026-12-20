"""Compatibility import for structdesignpy.elements.common_bending_2d."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("structdesignpy.elements.common_bending_2d")
