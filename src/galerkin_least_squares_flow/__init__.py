"""Galerkin-supervised local flows fitted by polynomial least squares."""

from ngfield import (
    Geometry,
    Solution,
    Space,
    State,
    ZeroTrace,
    cos,
    exp,
    grad,
    inner,
    log,
    sin,
    sqrt,
    tanh,
)

from .flow import Flow, Samples, System

__version__ = "0.2.0"
__all__ = [
    "Flow",
    "Geometry",
    "Samples",
    "Solution",
    "Space",
    "State",
    "System",
    "ZeroTrace",
    "cos",
    "exp",
    "grad",
    "inner",
    "log",
    "sin",
    "sqrt",
    "tanh",
]
