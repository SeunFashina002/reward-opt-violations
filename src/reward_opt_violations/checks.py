"""Small input checks shared by the public model and training APIs."""

import math


def require_finite_number(name: str, value: object) -> float:
    """Return value as a float, rejecting booleans and non-finite numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def require_finite_nonnegative(name: str, value: object) -> float:
    """Return a finite number that is >= 0."""
    number = require_finite_number(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be nonnegative, got {value!r}")
    return number


def require_nonnegative_int(name: str, value: object) -> int:
    """Return a nonnegative int. Booleans are rejected."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def require_positive_int(name: str, value: object) -> int:
    """Return a strictly positive int. Booleans are rejected."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value
