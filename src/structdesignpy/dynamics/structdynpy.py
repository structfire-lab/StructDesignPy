"""Named facade for users retaining the StructDynPy spelling."""

from structdesignpy import dynamics as _api

__all__ = _api.__all__
_MODULES = ("linear_dynamics", "modal", "rayleigh", "spectrum")


def __getattr__(name: str):
    if name in __all__ or name in _MODULES:
        return getattr(_api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted((*__all__, *_MODULES))
