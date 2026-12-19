"""Physics validation tests for free and cylindrical restricted diffusion."""

import numpy as np
import pytest

from dwmri_sim.analysis import (
    compute_rmse,
    estimate_adc,
    van_gelderen_cylinder_perp_signal,
)
from dwmri_sim.engine import (
    check_environment,
    run_simulation,
    run_simulation_with_trajectories,
    verify_cylinder_confinement,
)
from dwmri_sim.substrates import (
    create_cylinder_substrate,
    create_free_substrate,
    get_orthogonal_direction,
)
from dwmri_sim.waveforms import generate_pgse_waveform, stejskal_tanner_signal


def test_environment_reports_disimpy_and_packages():
    env = check_environment()
    assert env["disimpy_version"] == "0.3.0"
    assert "numba_version" in env


def test_free_diffusion_matches_stejskal_tanner():
    bvals_si = np.array([0.0, 500e6, 1000e6, 2000e6, 3000e6])
    d0 = 2.0e-9
    grad, dt, eff_b = generate_pgse_waveform(10e-3, 30e-3, 400, bvals_si)
    sub = create_free_substrate()
    sim, _ = run_simulation(
        n_walkers=4_000,
        diffusivity=d0,
        gradient=grad,
        dt=dt,
        substrate=sub,
        seed=42,
    )
    ana = stejskal_tanner_signal(eff_b, d0)
    assert sim[0] == pytest.approx(1.0, abs=1e-6)
    assert compute_rmse(sim, ana) < 0.025
    adc = estimate_adc(eff_b, sim, b_max_si=1000e6)
    assert adc["adc_m2_s"] == pytest.approx(d0, rel=0.06)


def test_cylinder_orientation_and_vangelderen_benchmark():
    bvals_si = np.array([0.0, 500e6, 1000e6, 2000e6, 3000e6])
    d0 = 2.0e-9
    radius_m = 2.5e-6
    axis = np.array([1.0, 0.0, 0.0])
    perp = get_orthogonal_direction(axis)

    g_par, dt, eff_b_par = generate_pgse_waveform(10e-3, 30e-3, 400, bvals_si, axis)
    g_perp, _, eff_b_perp = generate_pgse_waveform(10e-3, 30e-3, 400, bvals_si, perp)
    cyl = create_cylinder_substrate(radius_m, axis)

    sig_par, _ = run_simulation(4_000, d0, g_par, dt, cyl, seed=42)
    sig_perp, _ = run_simulation(4_000, d0, g_perp, dt, cyl, seed=42)

    ana_free = stejskal_tanner_signal(eff_b_par, d0)
    ana_perp = van_gelderen_cylinder_perp_signal(eff_b_perp, 10e-3, 30e-3, radius_m, d0)

    # Parallel diffusion equals unrestricted Stejskal-Tanner
    assert compute_rmse(sig_par, ana_free) < 0.025
    # Perpendicular diffusion is strongly restricted and matches Van Gelderen
    assert sig_perp[-1] > sig_par[-1] + 0.5
    assert compute_rmse(sig_perp, ana_perp) < 0.02


def test_cylinder_trajectory_confinement_tilted_axis():
    axis = np.array([1.0, 1.0, 0.5])
    radius_m = 2.5e-6
    grad, dt, _ = generate_pgse_waveform(
        10e-3, 30e-3, 300, np.array([0.0, 1000e6]), direction=axis
    )
    cyl = create_cylinder_substrate(radius_m, axis)
    _, traj, _ = run_simulation_with_trajectories(
        n_walkers=20,
        diffusivity=2.0e-9,
        gradient=grad,
        dt=dt,
        substrate=cyl,
        seed=7,
    )
    assert traj.shape == (301, 20, 3)
    conf = verify_cylinder_confinement(traj, radius_m=radius_m, axis=axis)
    assert conf["all_confined"] is True
    assert conf["violations"] == 0
    assert conf["max_relative_radius"] <= 1.0 + 1e-6


def test_cylinder_radius_increases_adc():
    bvals_si = np.array([0.0, 500e6, 1000e6])
    d0 = 2.0e-9
    axis = np.array([1.0, 0.0, 0.0])
    perp = get_orthogonal_direction(axis)
    g_perp, dt, eff_b = generate_pgse_waveform(10e-3, 30e-3, 400, bvals_si, perp)

    s_small, _ = run_simulation(3_000, d0, g_perp, dt, create_cylinder_substrate(1.0e-6, axis), seed=11)
    s_large, _ = run_simulation(3_000, d0, g_perp, dt, create_cylinder_substrate(5.0e-6, axis), seed=11)

    adc_small = estimate_adc(eff_b, s_small, b_max_si=1000e6)["adc_m2_s"]
    adc_large = estimate_adc(eff_b, s_large, b_max_si=1000e6)["adc_m2_s"]
    assert adc_small < adc_large < d0
