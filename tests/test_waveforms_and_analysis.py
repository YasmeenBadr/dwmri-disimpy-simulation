"""Tests for PGSE waveforms, Stejskal-Tanner equations, and quantitative analysis."""

import numpy as np
import pytest

from dwmri_sim.analysis import (
    compute_rmse,
    estimate_adc,
    van_gelderen_cylinder_perp_signal,
)
from dwmri_sim.waveforms import (
    GAMMA,
    analytical_pgse_bvalue,
    generate_pgse_waveform,
    stejskal_tanner_signal,
)


def test_pgse_waveform_bvalue_matches_analytical():
    delta = 10e-3
    DELTA = 30e-3
    b_target = np.array([0.0, 500e6, 1500e6, 3000e6])
    grad, dt, b_eff = generate_pgse_waveform(
        delta=delta,
        DELTA=DELTA,
        n_t=1000,
        bvals_si=b_target,
        direction=np.array([1.0, 0.0, 0.0]),
    )
    assert grad.shape == (4, 1000, 3)
    assert dt > 0
    np.testing.assert_allclose(b_eff, b_target, rtol=1e-3, atol=1e-6)

    # Verify analytical b-value equation using peak gradient amplitude
    g_amp = np.max(np.abs(grad[:, :, 0]), axis=1)
    b_ana = analytical_pgse_bvalue(g_amp, delta=delta, DELTA=DELTA)
    np.testing.assert_allclose(b_ana, b_target, rtol=1e-2, atol=1e5)


def test_stejskal_tanner_and_adc_recovery():
    bvals_si = np.linspace(0.0, 1000e6, 6)
    d0 = 2.1e-9
    sig = stejskal_tanner_signal(bvals_si, d0)
    assert sig[0] == pytest.approx(1.0)
    adc = estimate_adc(bvals_si, sig, b_max_si=1000e6)
    assert adc["adc_m2_s"] == pytest.approx(d0, rel=1e-10)
    assert adc["r2"] == pytest.approx(1.0, abs=1e-12)
    assert compute_rmse(sig, sig) == 0.0


def test_van_gelderen_physical_trends():
    bvals_si = np.array([0.0, 1000e6, 3000e6])
    e_small = van_gelderen_cylinder_perp_signal(bvals_si, 10e-3, 30e-3, 1.0e-6, 2.0e-9)
    e_large = van_gelderen_cylinder_perp_signal(bvals_si, 10e-3, 30e-3, 5.0e-6, 2.0e-9)
    assert e_small[0] == pytest.approx(1.0)
    assert e_small[1] > e_small[2]
    # Smaller radius => stronger restriction => higher normalized signal
    assert e_small[2] > e_large[2]
