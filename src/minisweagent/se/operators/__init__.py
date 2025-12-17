"""SE Operators package.

Provides operator system for trajectory-based self-improvement.
Supports three evolve modes: summary, abstract, both.
"""

from .base import BaseOperator, TemplateOperator, TrajectoryInfo, EvolveMode
from .registry import create_operator, get_operator_class, list_operators, register_operator

# Import concrete operators to trigger registration
from . import alternative_strategy, crossover, planning, traj_pool_summary  # noqa: F401

__all__ = [
    "BaseOperator",
    "TemplateOperator",
    "TrajectoryInfo",
    "EvolveMode",
    "register_operator",
    "get_operator_class",
    "create_operator",
    "list_operators",
]

