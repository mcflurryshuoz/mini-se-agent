"""Operator registry system for SE framework."""

from pathlib import Path

from .base import BaseOperator

_REGISTRY: dict[str, type[BaseOperator]] = {}


def register_operator(name: str, operator_class: type[BaseOperator]) -> None:
    """Register an operator class."""
    if not issubclass(operator_class, BaseOperator):
        raise ValueError(f"Operator {operator_class} must inherit from BaseOperator")
    _REGISTRY[name] = operator_class


def get_operator_class(name: str) -> type[BaseOperator] | None:
    """Get operator class by name."""
    return _REGISTRY.get(name)


def create_operator(name: str, config: dict, model=None, pool_path: Path | None = None,
                    evolve_modes: str | list[str] = "both") -> BaseOperator | None:
    """Create operator instance.
    
    Args:
        name: Operator name
        config: Operator configuration
        model: LLM model instance
        pool_path: Path to instance pool
        evolve_modes: Single mode or list of modes ("summary", "abstract", "both").
                     If list, operator generates multiple strategies per trajectory.
    """
    cls = get_operator_class(name)
    if cls is None:
        return None
    return cls(config, model, pool_path=pool_path, evolve_modes=evolve_modes)


def list_operators() -> dict[str, str]:
    """List all registered operators."""
    return {name: cls.__name__ for name, cls in _REGISTRY.items()}

