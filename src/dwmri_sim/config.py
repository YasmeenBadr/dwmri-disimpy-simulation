"""Configuration dataclasses and default physical/acquisition parameters."""

from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    """Default simulation and PGSE acquisition parameters (SI units).

    Attributes
    ----------
    n_walkers : int
        Number of Monte Carlo random walkers (default 20,000; full runs 50,000-100,000).
    diffusivity : float
        Intrinsic free diffusion coefficient D0 in m^2/s (default 2.0e-9).
    delta : float
        PGSE gradient pulse duration in seconds (default 10 ms).
    DELTA : float
        PGSE diffusion time (pulse separation) in seconds (default 30 ms).
    n_t : int
        Number of discrete time points in the gradient waveform (default 1000).
    b_values_mm2_s : tuple of float
        Diffusion weighting b-values in s/mm^2 (0 to 3000 s/mm^2).
    cylinder_radius_um : float
        Default cylinder radius in micrometers (default 2.5 um).
    cylinder_axis : tuple of float
        Unit direction vector of the infinite cylinder axis (default x-axis).
    adc_bmax_mm2_s : float
        Maximum b-value (s/mm^2) used for low-b log-linear ADC estimation.
    seed : int
        Random seed for reproducibility.
    """

    n_walkers: int = 20_000
    diffusivity: float = 2.0e-9
    delta: float = 10e-3
    DELTA: float = 30e-3
    n_t: int = 1000
    b_values_mm2_s: Tuple[float, ...] = tuple(np.linspace(0.0, 3000.0, 16).tolist())
    cylinder_radius_um: float = 2.5
    cylinder_axis: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    adc_bmax_mm2_s: float = 1000.0
    seed: int = 123

    @property
    def b_values_si(self) -> np.ndarray:
        """Return b-values converted from s/mm^2 to SI units (s/m^2)."""
        return np.asarray(self.b_values_mm2_s, dtype=np.float64) * 1e6

    @property
    def cylinder_radius_m(self) -> float:
        """Return default cylinder radius in meters."""
        return self.cylinder_radius_um * 1e-6

    @property
    def cylinder_axis_vec(self) -> np.ndarray:
        """Return normalized cylinder axis vector."""
        vec = np.asarray(self.cylinder_axis, dtype=np.float64)
        return vec / np.linalg.norm(vec)


@dataclass(frozen=True)
class ExperimentSuiteConfig:
    """Parameter grids for Phases 1-4 of the experimental pipeline."""

    # Phase 1: Convergence sweeps
    convergence_walkers: Tuple[int, ...] = (1_000, 5_000, 10_000, 25_000, 50_000, 100_000)
    convergence_n_t: Tuple[int, ...] = (100, 250, 500, 1000, 2000)

    # Phase 2: Trajectory visualization
    trajectory_n_walkers: int = 25
    trajectory_n_t: int = 1000
    trajectory_radius_um: float = 2.5

    # Phase 3B: Cylinder radius sweep (um)
    radii_um: Tuple[float, ...] = (1.0, 2.5, 5.0, 10.0)

    # Phase 3C: Intrinsic diffusivity sweep (m^2/s)
    diffusivities_m2_s: Tuple[float, ...] = (0.5e-9, 1.0e-9, 2.0e-9, 3.0e-9)

    # Phase 3D: Diffusion time DELTA sweep (s)
    diffusion_times_s: Tuple[float, ...] = (15e-3, 20e-3, 30e-3, 50e-3, 80e-3, 120e-3)
    diffusion_time_step_dt_s: float = 40e-6  # Fixed dt across DELTA sweep
    diffusion_time_bvals_mm2_s: Tuple[float, ...] = (0.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0)
