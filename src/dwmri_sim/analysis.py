"""Quantitative analysis: RMSE, log-linear ADC estimation, and analytical references."""

from typing import Dict
import numpy as np
from scipy.optimize import brentq
from scipy.special import jvp

from .waveforms import GAMMA


def compute_rmse(simulated: np.ndarray, reference: np.ndarray) -> float:
    """Compute Root Mean Square Error between simulated and reference signals."""
    simulated = np.asarray(simulated, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return float(np.sqrt(np.mean((simulated - reference) ** 2)))


def compute_mae(simulated: np.ndarray, reference: np.ndarray) -> float:
    """Compute Mean Absolute Error between simulated and reference signals."""
    simulated = np.asarray(simulated, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return float(np.mean(np.abs(simulated - reference)))


def estimate_adc(
    bvals_si: np.ndarray,
    normalized_signal: np.ndarray,
    b_max_si: float = 1000e6,
) -> Dict[str, float]:
    """Estimate Apparent Diffusion Coefficient (ADC) from the low-b log-linear fit.

    Fits ln(S(b) / S0) = -ADC * b over 0 <= b <= b_max_si.
    Returns both zero-intercept OLS ADC (canonical Stejskal-Tanner low-b fit)
    and free-intercept linear regression slope/R^2 diagnostics.
    """
    bvals_si = np.asarray(bvals_si, dtype=np.float64)
    signal = np.asarray(normalized_signal, dtype=np.float64)

    mask = (bvals_si >= 0.0) & (bvals_si <= float(b_max_si)) & (signal > 0.0)
    b_fit = bvals_si[mask]
    if len(b_fit) < 2 or np.allclose(b_fit, 0.0):
        raise ValueError("Need at least two valid points (including b > 0) for ADC fit")

    y_fit = np.log(signal[mask])

    # Zero-intercept least squares: y = -ADC * b -> ADC = -(b . y) / (b . b)
    adc_si = float(-np.dot(b_fit, y_fit) / np.dot(b_fit, b_fit))
    y_pred = -adc_si * b_fit
    ss_res = float(np.sum((y_fit - y_pred) ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0

    # Free-intercept OLS for diagnostic comparison
    slope, intercept = np.polyfit(b_fit, y_fit, 1)

    return {
        "adc_m2_s": adc_si,
        "adc_mm2_s": adc_si * 1e6,
        "adc_free_intercept_m2_s": float(-slope),
        "intercept": float(intercept),
        "r2": r2,
        "n_points": int(len(b_fit)),
        "b_max_mm2_s": float(np.max(b_fit) / 1e6),
    }


def _bessel_j1_prime_roots(n_roots: int = 20) -> np.ndarray:
    """Compute positive roots of J_1'(x) = 0 for cylindrical diffusion eigenvalues."""
    roots = []
    # Roots of J1'(x) interleave with J1(x) zeros; first root ~1.84118, spacing ~pi
    x_left = 1.0
    step = 0.5
    while len(roots) < n_roots:
        x_right = x_left + step
        if jvp(1, x_left, 1) * jvp(1, x_right, 1) < 0:
            root = brentq(lambda x: jvp(1, x, 1), x_left, x_right)
            roots.append(root)
            x_left = root + 0.5
        else:
            x_left = x_right
    return np.asarray(roots, dtype=np.float64)


_J1_PRIME_ROOTS = _bessel_j1_prime_roots(25)


def van_gelderen_cylinder_perp_signal(
    bvals_si: np.ndarray,
    delta: float,
    DELTA: float,
    radius_m: float,
    diffusivity: float,
) -> np.ndarray:
    """Van Gelderen (1994) Gaussian phase approximation for perpendicular cylinder PGSE.

    Provides an analytical physical benchmark for restricted diffusion perpendicular
    to an impermeable infinite cylinder of radius R.
    """
    bvals_si = np.asarray(bvals_si, dtype=np.float64)
    # Recover rectangular PGSE gradient amplitude G from b = gamma^2 G^2 delta^2 (DELTA - delta/3)
    denom = (GAMMA ** 2) * (delta ** 2) * (DELTA - delta / 3.0)
    G2 = bvals_si / denom

    alphas = _J1_PRIME_ROOTS / float(radius_m)  # m^-1
    D = float(diffusivity)
    ln_E = np.zeros_like(bvals_si, dtype=np.float64)

    for alpha in alphas:
        a2 = alpha ** 2
        a2D = a2 * D
        factor = 2.0 / ((a2 * (radius_m ** 2) - 1.0) * (a2 ** 3) * (D ** 2))
        time_term = (
            2.0 * a2D * delta
            - 2.0
            + 2.0 * np.exp(-a2D * delta)
            + 2.0 * np.exp(-a2D * DELTA)
            - np.exp(-a2D * (DELTA - delta))
            - np.exp(-a2D * (DELTA + delta))
        )
        ln_E -= (GAMMA ** 2) * G2 * factor * time_term

    return np.exp(ln_E)
