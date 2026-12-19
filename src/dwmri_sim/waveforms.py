"""PGSE gradient waveform generation and analytical Stejskal-Tanner helpers."""

from typing import Tuple, Union
import numpy as np
from disimpy import gradients as disimpy_gradients

GAMMA: float = float(disimpy_gradients.GAMMA)  # 267.513e6 rad/(s*T)


def analytical_pgse_bvalue(
    gradient_amplitude: Union[float, np.ndarray],
    delta: float,
    DELTA: float,
) -> Union[float, np.ndarray]:
    """Compute analytical b-value (s/m^2) for a rectangular PGSE sequence.

    b = gamma^2 * G^2 * delta^2 * (DELTA - delta / 3)
    """
    return (GAMMA ** 2) * (gradient_amplitude ** 2) * (delta ** 2) * (DELTA - delta / 3.0)


def stejskal_tanner_signal(
    bvals_si: np.ndarray,
    diffusivity: float,
) -> np.ndarray:
    """Compute analytical free-diffusion signal E(b) = exp(-b * D0)."""
    bvals_si = np.asarray(bvals_si, dtype=np.float64)
    return np.exp(-bvals_si * float(diffusivity))


def generate_pgse_waveform(
    delta: float,
    DELTA: float,
    n_t: int,
    bvals_si: np.ndarray,
    direction: np.ndarray = np.array([1.0, 0.0, 0.0]),
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Generate Disimpy-compatible PGSE gradient waveform array and effective b-values.

    Parameters
    ----------
    delta : float
        Diffusion gradient pulse duration (s).
    DELTA : float
        Diffusion time / pulse separation (s).
    n_t : int
        Number of discrete time points.
    bvals_si : np.ndarray
        1D array of target b-values in SI units (s/m^2).
    direction : np.ndarray
        3D unit direction vector (shape (3,)) or per-measurement array (n_meas, 3).

    Returns
    -------
    gradient : np.ndarray
        Gradient waveform array of shape (n_meas, n_t, 3) in T/m.
    dt : float
        Time-step duration in seconds.
    effective_bvals_si : np.ndarray
        Numerically integrated b-values from disimpy.gradients.calc_b (s/m^2).
    """
    bvals_si = np.asarray(bvals_si, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)

    if direction.ndim == 1:
        unit_dir = direction / np.linalg.norm(direction)
        bvecs = np.tile(unit_dir, (len(bvals_si), 1))
    elif direction.ndim == 2 and direction.shape == (len(bvals_si), 3):
        norms = np.linalg.norm(direction, axis=1, keepdims=True)
        bvecs = direction / norms
    else:
        raise ValueError(
            f"direction must have shape (3,) or ({len(bvals_si)}, 3), got {direction.shape}"
        )

    gradient, dt = disimpy_gradients.pgse(
        delta=float(delta),
        DELTA=float(DELTA),
        n_t=int(n_t),
        bvals=bvals_si,
        bvecs=bvecs,
    )
    effective_bvals_si = disimpy_gradients.calc_b(gradient, dt)
    return gradient, float(dt), effective_bvals_si
