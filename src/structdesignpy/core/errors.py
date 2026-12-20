"""Typed failures without a partially published material state.

Independent contract: imports only the standard library, NumPy and the other two
contracts (core.errors, core.numbers, materials.contracts); never a solver, element or
engine module. Origin: K0-2A contracts (FS#6). Moved in R12 (DEC-02) from
``firestructpy.k0.core.errors`` with the code unchanged; the old path is an import alias.
"""


class ContractError(Exception):
    """Structured diagnostic for one failed operation."""

    def __init__(
        self,
        code: str,
        operation: str,
        detail: str,
        *,
        field: str | None = None,
        point_ids: tuple[int, ...] = (),
    ) -> None:
        self.code = code
        self.operation = operation
        self.detail = detail
        self.field = field
        self.point_ids = tuple(point_ids)
        super().__init__(f"{operation}: {code}: {field}: {detail}; points={self.point_ids}")


class InputError(ContractError, ValueError):
    """Invalid or unsupported input."""


class IntegrationError(ContractError, RuntimeError):
    """Valid input but local update or derivative could not be resolved."""


class NumericalFailure(ContractError, RuntimeError):
    """Nonfinite output or violated internal result invariant."""


__all__ = [
    "ContractError",
    "InputError",
    "IntegrationError",
    "NumericalFailure",
]
