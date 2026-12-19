"""CLI entry point for running the Disimpy DW-MRI simulation pipeline."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dwmri_sim.config import ExperimentSuiteConfig, SimulationConfig
from dwmri_sim.experiments import run_all_phases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Diffusion-Weighted MRI Monte Carlo Simulation Pipeline (Disimpy / Numba CPU)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory for generated CSVs, figures, and metrics.json",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "disimpy", "cpu"],
        default="auto",
        help="Execution backend ('auto' uses Disimpy CUDA if available, else Numba CPU)",
    )
    parser.add_argument(
        "--phases",
        default="all",
        help="Phases to run: 'all' or comma-separated subset like '1,2'",
    )
    parser.add_argument(
        "--n-walkers",
        type=int,
        default=20_000,
        help="Number of walkers for main simulations (default: 20000)",
    )
    parser.add_argument(
        "--n-t",
        type=int,
        default=1000,
        help="Number of time steps in PGSE waveform (default: 1000)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke-test configuration with fewer walkers and steps",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        sim_cfg = SimulationConfig(n_walkers=2_000, n_t=300)
        suite_cfg = ExperimentSuiteConfig(
            convergence_walkers=(500, 1_000, 2_000, 5_000),
            convergence_n_t=(100, 200, 300, 500),
            trajectory_n_walkers=12,
            trajectory_n_t=300,
            diffusion_time_step_dt_s=100e-6,
        )
    else:
        sim_cfg = SimulationConfig(n_walkers=args.n_walkers, n_t=args.n_t)
        suite_cfg = ExperimentSuiteConfig()

    summary = run_all_phases(
        output_dir=args.output_dir,
        sim_cfg=sim_cfg,
        suite_cfg=suite_cfg,
        backend=args.backend,
        phases=args.phases,
    )
    print(json.dumps({
        "elapsed_seconds": summary["elapsed_seconds"],
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
