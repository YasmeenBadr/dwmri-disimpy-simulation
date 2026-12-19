"""End-to-end experimental workflow covering Phases 1 through 4."""

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .analysis import compute_rmse, estimate_adc, van_gelderen_cylinder_perp_signal
from .config import ExperimentSuiteConfig, SimulationConfig
from .engine import (
    check_environment,
    resolve_backend,
    run_cuda_test_kernel,
    run_simulation,
    run_simulation_with_trajectories,
    verify_cylinder_confinement,
)
from .substrates import (
    create_cylinder_substrate,
    create_free_substrate,
    get_orthogonal_direction,
)
from .visualization import (
    plot_adc_summary,
    plot_convergence,
    plot_experiment_a_orientation,
    plot_experiment_b_radii,
    plot_experiment_c_diffusivity,
    plot_experiment_d_diffusion_time,
    plot_free_diffusion_validation,
    plot_pgse_waveform,
    plot_trajectories_comparison,
)
from .waveforms import generate_pgse_waveform, stejskal_tanner_signal


def _ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    data_dir = output_dir / "data"
    fig_dir = output_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return {"root": output_dir, "data": data_dir, "figures": fig_dir}


def run_phase1_baseline_and_convergence(
    sim_cfg: SimulationConfig,
    suite_cfg: ExperimentSuiteConfig,
    dirs: Dict[str, Path],
    backend: str = "auto",
) -> Dict[str, Any]:
    """Phase 1: Environment verification, PGSE free-diffusion baseline, and N/dt convergence."""
    env = check_environment()
    cuda_test = run_cuda_test_kernel()
    used_backend = resolve_backend(backend)

    bvals_si = sim_cfg.b_values_si
    bvals_mm2_s = np.asarray(sim_cfg.b_values_mm2_s)
    gradient, dt, eff_bvals_si = generate_pgse_waveform(
        delta=sim_cfg.delta,
        DELTA=sim_cfg.DELTA,
        n_t=sim_cfg.n_t,
        bvals_si=bvals_si,
        direction=np.array([1.0, 0.0, 0.0]),
    )
    plot_pgse_waveform(gradient, dt, bvals_mm2_s, dirs["figures"] / "fig01_pgse_waveforms.png")

    free_sub = create_free_substrate()
    sim_free, _ = run_simulation(
        n_walkers=sim_cfg.n_walkers,
        diffusivity=sim_cfg.diffusivity,
        gradient=gradient,
        dt=dt,
        substrate=free_sub,
        seed=sim_cfg.seed,
        backend=used_backend,
    )
    ana_free = stejskal_tanner_signal(eff_bvals_si, sim_cfg.diffusivity)
    rmse_free = compute_rmse(sim_free, ana_free)
    adc_free = estimate_adc(eff_bvals_si, sim_free, b_max_si=sim_cfg.adc_bmax_mm2_s * 1e6)

    pd.DataFrame({
        "b_target_mm2_s": bvals_mm2_s,
        "b_effective_mm2_s": eff_bvals_si / 1e6,
        "sim_free_signal": sim_free,
        "analytical_stejskal_tanner": ana_free,
        "abs_error": np.abs(sim_free - ana_free),
    }).to_csv(dirs["data"] / "phase1_free_baseline.csv", index=False)

    plot_free_diffusion_validation(
        bvals_mm2_s=eff_bvals_si / 1e6,
        sim_signal=sim_free,
        analytical_signal=ana_free,
        rmse=rmse_free,
        adc_result=adc_free,
        diffusivity=sim_cfg.diffusivity,
        out_path=dirs["figures"] / "fig02_free_diffusion_validation.png",
    )

    # Convergence with walker count N
    walker_rows = []
    for n_w in suite_cfg.convergence_walkers:
        sig_w, _ = run_simulation(
            n_walkers=int(n_w),
            diffusivity=sim_cfg.diffusivity,
            gradient=gradient,
            dt=dt,
            substrate=free_sub,
            seed=sim_cfg.seed,
            backend=used_backend,
        )
        r = compute_rmse(sig_w, ana_free)
        walker_rows.append({"n_walkers": int(n_w), "rmse": r})
    df_w = pd.DataFrame(walker_rows)
    df_w.to_csv(dirs["data"] / "phase1_convergence_walkers.csv", index=False)

    # Convergence with time-step resolution n_t / dt
    nt_rows = []
    for nt in suite_cfg.convergence_n_t:
        g_nt, dt_nt, b_eff_nt = generate_pgse_waveform(
            delta=sim_cfg.delta,
            DELTA=sim_cfg.DELTA,
            n_t=int(nt),
            bvals_si=bvals_si,
            direction=np.array([1.0, 0.0, 0.0]),
        )
        sig_nt, _ = run_simulation(
            n_walkers=sim_cfg.n_walkers,
            diffusivity=sim_cfg.diffusivity,
            gradient=g_nt,
            dt=dt_nt,
            substrate=free_sub,
            seed=sim_cfg.seed,
            backend=used_backend,
        )
        ana_nt = stejskal_tanner_signal(b_eff_nt, sim_cfg.diffusivity)
        r_nt = compute_rmse(sig_nt, ana_nt)
        nt_rows.append({"n_t": int(nt), "dt_s": dt_nt, "rmse": r_nt})
    df_nt = pd.DataFrame(nt_rows)
    df_nt.to_csv(dirs["data"] / "phase1_convergence_timestep.csv", index=False)

    plot_convergence(
        walker_counts=df_w["n_walkers"].to_numpy(),
        walker_rmses=df_w["rmse"].to_numpy(),
        n_t_values=df_nt["n_t"].to_numpy(),
        n_t_rmses=df_nt["rmse"].to_numpy(),
        dt_ms_values=df_nt["dt_s"].to_numpy() * 1e3,
        out_path=dirs["figures"] / "fig03_numerical_convergence.png",
    )

    return {
        "environment": env,
        "cuda_test": cuda_test,
        "backend": used_backend,
        "free_baseline_rmse": rmse_free,
        "free_baseline_adc": adc_free,
        "convergence_walkers": walker_rows,
        "convergence_timestep": nt_rows,
    }


def run_phase2_substrates_and_trajectories(
    sim_cfg: SimulationConfig,
    suite_cfg: ExperimentSuiteConfig,
    dirs: Dict[str, Path],
    backend: str = "auto",
) -> Dict[str, Any]:
    """Phase 2: Construct free & cylindrical substrates, simulate trajectories, verify confinement."""
    used_backend = resolve_backend(backend)
    axis = sim_cfg.cylinder_axis_vec
    radius_m = suite_cfg.trajectory_radius_um * 1e-6

    gradient, dt, _ = generate_pgse_waveform(
        delta=sim_cfg.delta,
        DELTA=sim_cfg.DELTA,
        n_t=suite_cfg.trajectory_n_t,
        bvals_si=np.array([0.0, 1000e6]),
        direction=axis,
    )

    free_sub = create_free_substrate()
    cyl_sub = create_cylinder_substrate(radius_m=radius_m, orientation=axis)

    _, traj_free, _ = run_simulation_with_trajectories(
        n_walkers=suite_cfg.trajectory_n_walkers,
        diffusivity=sim_cfg.diffusivity,
        gradient=gradient,
        dt=dt,
        substrate=free_sub,
        seed=sim_cfg.seed,
        backend=used_backend,
    )
    _, traj_cyl, _ = run_simulation_with_trajectories(
        n_walkers=suite_cfg.trajectory_n_walkers,
        diffusivity=sim_cfg.diffusivity,
        gradient=gradient,
        dt=dt,
        substrate=cyl_sub,
        seed=sim_cfg.seed,
        backend=used_backend,
    )

    confinement = verify_cylinder_confinement(traj_cyl, radius_m=radius_m, axis=axis)
    np.save(dirs["data"] / "phase2_traj_free.npy", traj_free)
    np.save(dirs["data"] / "phase2_traj_cylinder.npy", traj_cyl)

    plot_trajectories_comparison(
        traj_free=traj_free,
        traj_cyl=traj_cyl,
        radius_m=radius_m,
        out_path=dirs["figures"] / "fig04_trajectories_free_vs_cylinder.png",
    )

    return {
        "backend": used_backend,
        "radius_um": suite_cfg.trajectory_radius_um,
        "n_walkers_recorded": suite_cfg.trajectory_n_walkers,
        "n_steps": suite_cfg.trajectory_n_t,
        "max_radial_distance_um": confinement["max_radial_distance_m"] * 1e6,
        "max_relative_radius": confinement["max_relative_radius"],
        "violations": confinement["violations"],
        "all_confined": confinement["all_confined"],
    }


def run_phase3_and_4_sweeps_and_analysis(
    sim_cfg: SimulationConfig,
    suite_cfg: ExperimentSuiteConfig,
    dirs: Dict[str, Path],
    backend: str = "auto",
) -> Dict[str, Any]:
    """Phases 3 & 4: Parametric sweeps (Exp A-D), analytical benchmarking, ADC fitting, plots."""
    used_backend = resolve_backend(backend)
    bvals_si = sim_cfg.b_values_si
    bvals_mm2_s = np.asarray(sim_cfg.b_values_mm2_s)
    b_max_adc = sim_cfg.adc_bmax_mm2_s * 1e6

    axis = sim_cfg.cylinder_axis_vec
    perp_dir = get_orthogonal_direction(axis)

    g_par, dt, eff_b_par = generate_pgse_waveform(
        sim_cfg.delta, sim_cfg.DELTA, sim_cfg.n_t, bvals_si, direction=axis
    )
    g_perp, _, eff_b_perp = generate_pgse_waveform(
        sim_cfg.delta, sim_cfg.DELTA, sim_cfg.n_t, bvals_si, direction=perp_dir
    )

    free_sub = create_free_substrate()
    cyl_default = create_cylinder_substrate(sim_cfg.cylinder_radius_m, axis)

    # ---- Experiment A: Free vs Parallel vs Perpendicular ----
    sig_free_a, _ = run_simulation(
        sim_cfg.n_walkers, sim_cfg.diffusivity, g_par, dt, free_sub, sim_cfg.seed, used_backend
    )
    sig_par_a, _ = run_simulation(
        sim_cfg.n_walkers, sim_cfg.diffusivity, g_par, dt, cyl_default, sim_cfg.seed, used_backend
    )
    sig_perp_a, _ = run_simulation(
        sim_cfg.n_walkers, sim_cfg.diffusivity, g_perp, dt, cyl_default, sim_cfg.seed, used_backend
    )
    ana_free_a = stejskal_tanner_signal(eff_b_par, sim_cfg.diffusivity)
    ana_perp_a = van_gelderen_cylinder_perp_signal(
        eff_b_perp, sim_cfg.delta, sim_cfg.DELTA, sim_cfg.cylinder_radius_m, sim_cfg.diffusivity
    )

    pd.DataFrame({
        "b_mm2_s": bvals_mm2_s,
        "free_mc": sig_free_a,
        "parallel_mc": sig_par_a,
        "perpendicular_mc": sig_perp_a,
        "analytical_stejskal_tanner": ana_free_a,
        "analytical_van_gelderen_perp": ana_perp_a,
    }).to_csv(dirs["data"] / "exp_a_orientation.csv", index=False)

    plot_experiment_a_orientation(
        bvals_mm2_s=bvals_mm2_s,
        free_sig=sig_free_a,
        parallel_sig=sig_par_a,
        perp_sig=sig_perp_a,
        analytical_free=ana_free_a,
        analytical_perp=ana_perp_a,
        radius_um=sim_cfg.cylinder_radius_um,
        out_path=dirs["figures"] / "fig05_exp_a_orientation.png",
    )

    exp_a_metrics = {
        "rmse_free_vs_st": compute_rmse(sig_free_a, ana_free_a),
        "rmse_parallel_vs_free_st": compute_rmse(sig_par_a, ana_free_a),
        "rmse_perp_vs_vangelderen": compute_rmse(sig_perp_a, ana_perp_a),
        "adc_free": estimate_adc(eff_b_par, sig_free_a, b_max_adc),
        "adc_parallel": estimate_adc(eff_b_par, sig_par_a, b_max_adc),
        "adc_perpendicular": estimate_adc(eff_b_perp, sig_perp_a, b_max_adc),
    }

    # ---- Experiment B: Cylinder radius sweep ----
    radii_um = list(suite_cfg.radii_um)
    sig_by_r: Dict[float, np.ndarray] = {}
    ana_by_r: Dict[float, np.ndarray] = {}
    adc_by_r: Dict[float, Dict[str, float]] = {}
    df_b = pd.DataFrame({"b_mm2_s": bvals_mm2_s})

    for r_um in radii_um:
        r_m = r_um * 1e-6
        sub_r = create_cylinder_substrate(r_m, axis)
        sig_r, _ = run_simulation(
            sim_cfg.n_walkers, sim_cfg.diffusivity, g_perp, dt, sub_r, sim_cfg.seed, used_backend
        )
        ana_r = van_gelderen_cylinder_perp_signal(
            eff_b_perp, sim_cfg.delta, sim_cfg.DELTA, r_m, sim_cfg.diffusivity
        )
        sig_by_r[r_um] = sig_r
        ana_by_r[r_um] = ana_r
        adc_by_r[r_um] = estimate_adc(eff_b_perp, sig_r, b_max_adc)
        df_b[f"perp_R_{r_um}um_mc"] = sig_r
        df_b[f"perp_R_{r_um}um_analytical"] = ana_r

    df_b.to_csv(dirs["data"] / "exp_b_cylinder_radius.csv", index=False)
    plot_experiment_b_radii(
        bvals_mm2_s=bvals_mm2_s,
        radii_um=radii_um,
        signals_by_r=sig_by_r,
        analytical_by_r=ana_by_r,
        free_sig=sig_free_a,
        out_path=dirs["figures"] / "fig06_exp_b_cylinder_radius.png",
    )

    # ---- Experiment C: Intrinsic diffusivity D0 sweep ----
    diffusivities = list(suite_cfg.diffusivities_m2_s)
    free_by_d: Dict[float, np.ndarray] = {}
    perp_by_d: Dict[float, np.ndarray] = {}
    adc_free_by_d: Dict[float, Dict[str, float]] = {}
    adc_perp_by_d: Dict[float, Dict[str, float]] = {}
    df_c = pd.DataFrame({"b_mm2_s": bvals_mm2_s})

    for d0 in diffusivities:
        sf_d, _ = run_simulation(
            sim_cfg.n_walkers, d0, g_par, dt, free_sub, sim_cfg.seed, used_backend
        )
        sp_d, _ = run_simulation(
            sim_cfg.n_walkers, d0, g_perp, dt, cyl_default, sim_cfg.seed, used_backend
        )
        free_by_d[d0] = sf_d
        perp_by_d[d0] = sp_d
        adc_free_by_d[d0] = estimate_adc(eff_b_par, sf_d, b_max_adc)
        adc_perp_by_d[d0] = estimate_adc(eff_b_perp, sp_d, b_max_adc)
        tag = f"{d0*1e9:g}e-9"
        df_c[f"free_D0_{tag}"] = sf_d
        df_c[f"perp_D0_{tag}"] = sp_d

    df_c.to_csv(dirs["data"] / "exp_c_intrinsic_diffusivity.csv", index=False)
    plot_experiment_c_diffusivity(
        bvals_mm2_s=bvals_mm2_s,
        diffusivities=diffusivities,
        free_by_d=free_by_d,
        perp_by_d=perp_by_d,
        radius_um=sim_cfg.cylinder_radius_um,
        out_path=dirs["figures"] / "fig07_exp_c_diffusivity.png",
    )

    # ---- Experiment D: Diffusion time DELTA sweep ----
    deltas_s = list(suite_cfg.diffusion_times_s)
    deltas_ms = [d * 1e3 for d in deltas_s]
    bvals_d_mm2_s = np.asarray(suite_cfg.diffusion_time_bvals_mm2_s, dtype=np.float64)
    bvals_d_si = bvals_d_mm2_s * 1e6

    perp_by_delta: Dict[float, np.ndarray] = {}
    par_by_delta: Dict[float, np.ndarray] = {}
    adc_perp_by_delta: Dict[float, float] = {}
    adc_par_by_delta: Dict[float, float] = {}
    df_d_rows = []

    for d_s, d_ms in zip(deltas_s, deltas_ms):
        T_total = sim_cfg.delta + d_s
        n_t_delta = max(200, int(round(T_total / suite_cfg.diffusion_time_step_dt_s)) + 1)
        g_d_perp, dt_d, b_eff_d_perp = generate_pgse_waveform(
            sim_cfg.delta, d_s, n_t_delta, bvals_d_si, direction=perp_dir
        )
        g_d_par, _, b_eff_d_par = generate_pgse_waveform(
            sim_cfg.delta, d_s, n_t_delta, bvals_d_si, direction=axis
        )
        sig_d_perp, _ = run_simulation(
            sim_cfg.n_walkers, sim_cfg.diffusivity, g_d_perp, dt_d, cyl_default, sim_cfg.seed, used_backend
        )
        sig_d_par, _ = run_simulation(
            sim_cfg.n_walkers, sim_cfg.diffusivity, g_d_par, dt_d, cyl_default, sim_cfg.seed, used_backend
        )
        perp_by_delta[d_ms] = sig_d_perp
        par_by_delta[d_ms] = sig_d_par
        adc_perp_d = estimate_adc(b_eff_d_perp, sig_d_perp, b_max_adc)
        adc_par_d = estimate_adc(b_eff_d_par, sig_d_par, b_max_adc)
        adc_perp_by_delta[d_ms] = adc_perp_d["adc_m2_s"]
        adc_par_by_delta[d_ms] = adc_par_d["adc_m2_s"]

        for b_mm2, sp, spr in zip(bvals_d_mm2_s, sig_d_perp, sig_d_par):
            df_d_rows.append({
                "DELTA_ms": d_ms,
                "n_t": n_t_delta,
                "dt_us": dt_d * 1e6,
                "b_mm2_s": b_mm2,
                "perp_signal": sp,
                "parallel_signal": spr,
            })

    pd.DataFrame(df_d_rows).to_csv(dirs["data"] / "exp_d_diffusion_time.csv", index=False)
    plot_experiment_d_diffusion_time(
        bvals_mm2_s=bvals_d_mm2_s,
        deltas_ms=deltas_ms,
        perp_by_delta=perp_by_delta,
        adc_perp_by_delta=adc_perp_by_delta,
        adc_parallel_by_delta=adc_par_by_delta,
        d0=sim_cfg.diffusivity,
        radius_um=sim_cfg.cylinder_radius_um,
        out_path=dirs["figures"] / "fig08_exp_d_diffusion_time.png",
    )

    # ---- Phase 4 Summary ADC figure ----
    plot_adc_summary(
        radii_um=radii_um,
        adc_vs_r=[adc_by_r[r]["adc_m2_s"] for r in radii_um],
        deltas_ms=deltas_ms,
        adc_vs_delta=[adc_perp_by_delta[d] for d in deltas_ms],
        diffusivities=diffusivities,
        adc_free_vs_d0=[adc_free_by_d[d0]["adc_m2_s"] for d0 in diffusivities],
        adc_perp_vs_d0=[adc_perp_by_d[d0]["adc_m2_s"] for d0 in diffusivities],
        d0_default=sim_cfg.diffusivity,
        out_path=dirs["figures"] / "fig09_adc_summary.png",
    )

    return {
        "backend": used_backend,
        "experiment_a": exp_a_metrics,
        "experiment_b_adc_by_radius_um": {str(r): adc_by_r[r] for r in radii_um},
        "experiment_c_adc_free_by_d0": {f"{d0*1e9:g}e-9": adc_free_by_d[d0] for d0 in diffusivities},
        "experiment_c_adc_perp_by_d0": {f"{d0*1e9:g}e-9": adc_perp_by_d[d0] for d0 in diffusivities},
        "experiment_d_adc_perp_m2_s_by_delta_ms": {str(d): adc_perp_by_delta[d] for d in deltas_ms},
        "experiment_d_adc_parallel_m2_s_by_delta_ms": {str(d): adc_par_by_delta[d] for d in deltas_ms},
    }


def run_all_phases(
    output_dir: Path = Path("results"),
    sim_cfg: Optional[SimulationConfig] = None,
    suite_cfg: Optional[ExperimentSuiteConfig] = None,
    backend: str = "auto",
    phases: str = "all",
) -> Dict[str, Any]:
    """Execute selected or all simulation phases and save quantitative metrics JSON."""
    sim_cfg = sim_cfg or SimulationConfig()
    suite_cfg = suite_cfg or ExperimentSuiteConfig()
    dirs = _ensure_dirs(Path(output_dir))

    t0 = time.perf_counter()
    summary: Dict[str, Any] = {
        "config": {
            "n_walkers": sim_cfg.n_walkers,
            "diffusivity_m2_s": sim_cfg.diffusivity,
            "delta_s": sim_cfg.delta,
            "DELTA_s": sim_cfg.DELTA,
            "n_t": sim_cfg.n_t,
            "cylinder_radius_um": sim_cfg.cylinder_radius_um,
            "seed": sim_cfg.seed,
        }
    }

    run_set = {"1", "2", "3", "4"} if phases == "all" else set(phases.split(","))

    if "1" in run_set:
        summary["phase1"] = run_phase1_baseline_and_convergence(sim_cfg, suite_cfg, dirs, backend)
    if "2" in run_set:
        summary["phase2"] = run_phase2_substrates_and_trajectories(sim_cfg, suite_cfg, dirs, backend)
    if "3" in run_set or "4" in run_set:
        summary["phases3_4"] = run_phase3_and_4_sweeps_and_analysis(sim_cfg, suite_cfg, dirs, backend)

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    with open(dirs["root"] / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
