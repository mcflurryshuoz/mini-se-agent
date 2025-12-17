"""Self-Evolve (SE) module for mini-SWE-agent.

This module provides multi-iteration execution with trajectory-based self-improvement.
It supports operators like crossover and alternative_strategy to generate insights
that enhance subsequent SWE-agent iterations.

Usage:
    mini-se config.yaml          # Run SE multi-iteration execution
    mini-se config.yaml --dry-run  # Validate config without running
"""

__all__ = ["operators", "utils"]

