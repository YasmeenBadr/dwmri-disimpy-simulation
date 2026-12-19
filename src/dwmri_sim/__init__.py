"""DW-MRI Monte Carlo Simulation Package built on Disimpy.

Course: Medical Imaging I (SBE 4120 / SBEG 473)
Team: Salma Ali Ibrahim, Raghad Abdelhameed, Yasmeen Badr, Malak Saad
"""

from .config import SimulationConfig, ExperimentSuiteConfig
from .waveforms import (
    GAMMA,
    generate_pgse_waveform,
    analytical_pgse_bvalue,
    stejskal_tanner_signal,
)
from .engine import (
    check_environment,
    resolve_backend,
    run_simulation,
    run_simulation_with_trajectories,
    verify_cylinder_confinement,
)
from .analysis import compute_rmse, estimate_adc

__all__ = [
    "GAMMA",
    "SimulationConfig",
    "ExperimentSuiteConfig",
    "generate_pgse_waveform",
    "analytical_pgse_bvalue",
    "stejskal_tanner_signal",
    "check_environment",
    "resolve_backend",
    "run_simulation",
    "run_simulation_with_trajectories",
    "verify_cylinder_confinement",
    "compute_rmse",
    "estimate_adc",
]
