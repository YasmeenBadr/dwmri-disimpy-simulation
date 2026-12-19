"""Substrate construction wrappers using Disimpy's substrate definitions."""

import numpy as np
from disimpy import substrates as disimpy_substrates


def create_free_substrate():
    """Create an unrestricted homogeneous diffusion substrate via Disimpy."""
    return disimpy_substrates.free()


def create_cylinder_substrate(
    radius_m: float,
    orientation: np.ndarray = np.array([1.0, 0.0, 0.0]),
):
    """Create an impermeable infinite cylinder substrate via Disimpy.

    Parameters
    ----------
    radius_m : float
        Cylinder radius in meters.
    orientation : np.ndarray
        3D vector defining the cylinder axis direction.
    """
    orientation = np.asarray(orientation, dtype=np.float64)
    if orientation.shape != (3,):
        raise ValueError(f"orientation must have shape (3,), got {orientation.shape}")
    norm = np.linalg.norm(orientation)
    if norm == 0:
        raise ValueError("orientation vector must be non-zero")
    return disimpy_substrates.cylinder(
        radius=float(radius_m),
        orientation=(orientation / norm).astype(np.float64),
    )


def get_orthogonal_direction(axis: np.ndarray) -> np.ndarray:
    """Return a unit vector perpendicular to the given 3D axis vector."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    candidate = np.array([0.0, 1.0, 0.0]) if abs(axis[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    perp = np.cross(axis, candidate)
    return perp / np.linalg.norm(perp)
