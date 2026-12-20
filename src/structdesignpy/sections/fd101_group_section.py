"""Compatibility import for structdesignpy.sections.two_group_section."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("structdesignpy.sections.two_group_section")
