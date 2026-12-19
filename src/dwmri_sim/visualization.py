"""Publication-quality Matplotlib visualizations for DW-MRI simulations."""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })


def plot_pgse_waveform(
    gradient: np.ndarray,
    dt: float,
    bvals_mm2_s: np.ndarray,
    out_path: Path,
) -> Path:
    """Plot PGSE gradient waveforms for selected b-values."""
    _apply_style()
    t_ms = np.arange(gradient.shape[1]) * dt * 1e3
    fig, ax = plt.subplots(figsize=(7.5, 4.0))

    indices = [0, len(bvals_mm2_s) // 3, (2 * len(bvals_mm2_s)) // 3, len(bvals_mm2_s) - 1]
    seen = set()
    for idx in indices:
        if idx in seen:
            continue
        seen.add(idx)
        g_mag = np.linalg.norm(gradient[idx], axis=1) * np.sign(gradient[idx, :, 0] + 1e-18)
        # Signed magnitude along primary axis
        primary = np.argmax(np.max(np.abs(gradient[idx]), axis=0))
        ax.plot(t_ms, gradient[idx, :, primary] * 1e3, label=f"b = {bvals_mm2_s[idx]:.0f} s/mm²", lw=1.8)

    ax.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Effective Gradient Amplitude (mT/m)")
    ax.set_title("Pulsed-Gradient Spin-Echo (PGSE) Effective Gradient Waveforms")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_free_diffusion_validation(
    bvals_mm2_s: np.ndarray,
    sim_signal: np.ndarray,
    analytical_signal: np.ndarray,
    rmse: float,
    adc_result: Dict[str, float],
    diffusivity: float,
    out_path: Path,
) -> Path:
    """Plot simulated free diffusion vs analytical Stejskal-Tanner curve."""
    _apply_style()
    b_1e3 = bvals_mm2_s / 1e3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Linear signal
    ax1.plot(b_1e3, analytical_signal, "-", lw=2.0, label="Analytical Stejskal–Tanner", color="#1f77b4")
    ax1.plot(b_1e3, sim_signal, "o", ms=5.5, label="Monte Carlo Simulation", color="#d62728")
    ax1.set_xlabel("b-value ($10^3$ s/mm²)")
    ax1.set_ylabel("Normalized Signal ($S / S_0$)")
    ax1.set_title(f"Free Diffusion Validation ($D_0 = {diffusivity*1e9:.1f} \\times 10^{{-9}}$ m²/s)")
    ax1.text(
        0.55, 0.72,
        f"RMSE = {rmse:.5f}\nEst. ADC = {adc_result['adc_m2_s']*1e9:.4f} $\\times 10^{{-9}}$ m²/s\n$R^2$ = {adc_result['r2']:.6f}",
        transform=ax1.transAxes,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        fontsize=8.5,
    )
    ax1.legend()

    # Log signal
    pos = sim_signal > 0
    ax2.plot(b_1e3, np.log(analytical_signal), "-", lw=2.0, label="Analytical: $-b D_0$", color="#1f77b4")
    ax2.plot(b_1e3[pos], np.log(sim_signal[pos]), "o", ms=5.5, label="Simulated $\\ln(S/S_0)$", color="#d62728")
    ax2.set_xlabel("b-value ($10^3$ s/mm²)")
    ax2.set_ylabel("$\\ln(S / S_0)$")
    ax2.set_title("Logarithmic Signal Attenuation (Free Diffusion)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_convergence(
    walker_counts: np.ndarray,
    walker_rmses: np.ndarray,
    n_t_values: np.ndarray,
    n_t_rmses: np.ndarray,
    dt_ms_values: np.ndarray,
    out_path: Path,
) -> Path:
    """Plot numerical convergence with respect to walker count N and time steps."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.loglog(walker_counts, walker_rmses, "o-", lw=2.0, ms=6, color="#1f77b4", label="Measured RMSE")
    # O(1/sqrt(N)) reference line anchored at middle point
    ref_idx = len(walker_counts) // 2
    ref_curve = walker_rmses[ref_idx] * np.sqrt(walker_counts[ref_idx] / walker_counts)
    ax1.loglog(walker_counts, ref_curve, "--", lw=1.4, color="#555555", label="$\\propto N^{-1/2}$ reference")
    ax1.set_xlabel("Number of Walkers ($N$)")
    ax1.set_ylabel("RMSE vs Stejskal–Tanner")
    ax1.set_title("Convergence with Walker Count ($N$)")
    ax1.legend()

    ax2.plot(dt_ms_values * 1e3, n_t_rmses, "s-", lw=2.0, ms=6, color="#ff7f0e", label="Measured RMSE")
    for nt, dt_val, r_val in zip(n_t_values, dt_ms_values * 1e3, n_t_rmses):
        ax2.annotate(f"$n_t$={nt}", (dt_val, r_val), textcoords="offset points", xytext=(4, 5), fontsize=8)
    ax2.set_xlabel("Time Step Duration $dt$ ($\\mu$s)")
    ax2.set_ylabel("RMSE vs Stejskal–Tanner")
    ax2.set_title("Convergence with Time-Step Resolution")
    ax2.invert_xaxis()
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_trajectories_comparison(
    traj_free: np.ndarray,
    traj_cyl: np.ndarray,
    radius_m: float,
    out_path: Path,
    max_show: int = 12,
) -> Path:
    """Plot 3D trajectories and 2D cross-section confinement for free vs cylinder."""
    _apply_style()
    fig = plt.figure(figsize=(14.5, 4.6))
    r_um = radius_m * 1e6

    # Panel 1: 3D Free Diffusion
    ax1 = fig.add_subplot(131, projection="3d")
    n_show = min(max_show, traj_free.shape[1])
    for w in range(n_show):
        p = traj_free[:, w, :] * 1e6
        ax1.plot(p[:, 0], p[:, 1], p[:, 2], lw=0.8, alpha=0.75)
    ax1.set_title("Free Diffusion (3D Trajectories)")
    ax1.set_xlabel("x ($\\mu$m)")
    ax1.set_ylabel("y ($\\mu$m)")
    ax1.set_zlabel("z ($\\mu$m)")

    # Panel 2: 3D Cylinder Restricted Diffusion (cylinder axis = x)
    ax2 = fig.add_subplot(132, projection="3d")
    n_show_c = min(max_show, traj_cyl.shape[1])
    x_min = float(np.min(traj_cyl[:, :n_show_c, 0]) * 1e6)
    x_max = float(np.max(traj_cyl[:, :n_show_c, 0]) * 1e6)
    theta = np.linspace(0, 2 * np.pi, 40)
    xs = np.linspace(x_min, x_max, 2)
    T, X = np.meshgrid(theta, xs)
    Y = r_um * np.cos(T)
    Z = r_um * np.sin(T)
    ax2.plot_wireframe(X, Y, Z, color="#888888", alpha=0.25, lw=0.6)
    for w in range(n_show_c):
        p = traj_cyl[:, w, :] * 1e6
        ax2.plot(p[:, 0], p[:, 1], p[:, 2], lw=0.8, alpha=0.8)
    ax2.set_title(f"Infinite Cylinder ($R = {r_um:.1f}\\,\\mu$m)")
    ax2.set_xlabel("x (axial, $\\mu$m)")
    ax2.set_ylabel("y ($\\mu$m)")
    ax2.set_zlabel("z ($\\mu$m)")

    # Panel 3: 2D Cross-section (y, z)
    ax3 = fig.add_subplot(133)
    circle = plt.Circle((0, 0), r_um, color="black", fill=False, lw=2.0, ls="--", label=f"Boundary $R={r_um:.1f}\\,\\mu$m")
    ax3.add_patch(circle)
    for w in range(min(6, traj_free.shape[1])):
        pf = traj_free[:, w, :] * 1e6
        ax3.plot(pf[:, 1], pf[:, 2], color="#1f77b4", alpha=0.35, lw=0.8, label="Free" if w == 0 else None)
    for w in range(min(8, traj_cyl.shape[1])):
        pc = traj_cyl[:, w, :] * 1e6
        ax3.plot(pc[:, 1], pc[:, 2], color="#d62728", alpha=0.75, lw=1.0, label="Cylinder" if w == 0 else None)
    ax3.set_aspect("equal", adjustable="box")
    lim = max(r_um * 3.0, float(np.percentile(np.abs(traj_free[:, :6, 1:3]) * 1e6, 95)))
    ax3.set_xlim(-lim, lim)
    ax3.set_ylim(-lim, lim)
    ax3.set_xlabel("y ($\\mu$m)")
    ax3.set_ylabel("z ($\\mu$m)")
    ax3.set_title("Cross-Sectional Projection ($y$-$z$)")
    ax3.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_experiment_a_orientation(
    bvals_mm2_s: np.ndarray,
    free_sig: np.ndarray,
    parallel_sig: np.ndarray,
    perp_sig: np.ndarray,
    analytical_free: np.ndarray,
    analytical_perp: np.ndarray,
    radius_um: float,
    out_path: Path,
) -> Path:
    """Plot Experiment A: Free vs Parallel vs Perpendicular cylinder diffusion."""
    _apply_style()
    b_1e3 = bvals_mm2_s / 1e3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.plot(b_1e3, analytical_free, "-", lw=1.8, color="#444444", label="Analytical Stejskal–Tanner")
    ax1.plot(b_1e3, free_sig, "o", ms=5, color="#1f77b4", label="Free Diffusion (MC)")
    ax1.plot(b_1e3, parallel_sig, "^-", lw=1.5, ms=5, color="#2ca02c", label="Cylinder Parallel (MC)")
    ax1.plot(b_1e3, perp_sig, "s", ms=5, color="#ff7f0e", label="Cylinder Perpendicular (MC)")
    ax1.plot(b_1e3, analytical_perp, "--", lw=1.6, color="#d62728", label="Van Gelderen Analytical (Perp)")
    ax1.set_xlabel("b-value ($10^3$ s/mm²)")
    ax1.set_ylabel("Normalized Signal ($S / S_0$)")
    ax1.set_title(f"Exp A: Gradient Orientation ($R = {radius_um:.1f}\\,\\mu$m)")
    ax1.legend(fontsize=8)

    ax2.plot(b_1e3, np.log(np.clip(free_sig, 1e-12, None)), "o-", lw=1.5, ms=4.5, color="#1f77b4", label="Free")
    ax2.plot(b_1e3, np.log(np.clip(parallel_sig, 1e-12, None)), "^-", lw=1.5, ms=4.5, color="#2ca02c", label="Parallel")
    ax2.plot(b_1e3, np.log(np.clip(perp_sig, 1e-12, None)), "s-", lw=1.5, ms=4.5, color="#ff7f0e", label="Perpendicular (MC)")
    ax2.plot(b_1e3, np.log(np.clip(analytical_perp, 1e-12, None)), "--", lw=1.5, color="#d62728", label="Perpendicular (Analytical)")
    ax2.set_xlabel("b-value ($10^3$ s/mm²)")
    ax2.set_ylabel("$\\ln(S / S_0)$")
    ax2.set_title("Exp A: Log Signal Attenuation vs b-value")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_experiment_b_radii(
    bvals_mm2_s: np.ndarray,
    radii_um: List[float],
    signals_by_r: Dict[float, np.ndarray],
    analytical_by_r: Dict[float, np.ndarray],
    free_sig: np.ndarray,
    out_path: Path,
) -> Path:
    """Plot Experiment B: Effect of cylinder radius R on perpendicular DW-MRI signal."""
    _apply_style()
    b_1e3 = bvals_mm2_s / 1e3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]

    ax1.plot(b_1e3, free_sig, "k--", lw=1.5, label="Free Diffusion")
    ax2.plot(b_1e3, np.log(np.clip(free_sig, 1e-12, None)), "k--", lw=1.5, label="Free Diffusion")

    for col, r_um in zip(colors, radii_um):
        sig = signals_by_r[r_um]
        ana = analytical_by_r[r_um]
        ax1.plot(b_1e3, sig, "o-", lw=1.6, ms=4.5, color=col, label=f"$R = {r_um:g}\\,\\mu$m (MC)")
        ax1.plot(b_1e3, ana, ":", lw=1.3, color=col)
        ax2.plot(b_1e3, np.log(np.clip(sig, 1e-12, None)), "o-", lw=1.6, ms=4.5, color=col, label=f"$R = {r_um:g}\\,\\mu$m")

    ax1.set_xlabel("b-value ($10^3$ s/mm²)")
    ax1.set_ylabel("Normalized Signal ($S / S_0$)")
    ax1.set_title("Exp B: Signal Attenuation vs Cylinder Radius (Perp)")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("b-value ($10^3$ s/mm²)")
    ax2.set_ylabel("$\\ln(S / S_0)$")
    ax2.set_title("Exp B: Log Attenuation vs Cylinder Radius")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_experiment_c_diffusivity(
    bvals_mm2_s: np.ndarray,
    diffusivities: List[float],
    free_by_d: Dict[float, np.ndarray],
    perp_by_d: Dict[float, np.ndarray],
    radius_um: float,
    out_path: Path,
) -> Path:
    """Plot Experiment C: Effect of intrinsic diffusivity D0."""
    _apply_style()
    b_1e3 = bvals_mm2_s / 1e3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = ["#2b83ba", "#abdda4", "#fdae61", "#d7191c"]

    for col, d0 in zip(colors, diffusivities):
        label = f"$D_0 = {d0*1e9:g} \\times 10^{{-9}}$ m²/s"
        ax1.plot(b_1e3, free_by_d[d0], "o-", lw=1.7, ms=4.5, color=col, label=label)
        ax2.plot(b_1e3, perp_by_d[d0], "s-", lw=1.7, ms=4.5, color=col, label=label)

    ax1.set_xlabel("b-value ($10^3$ s/mm²)")
    ax1.set_ylabel("Normalized Signal ($S / S_0$)")
    ax1.set_title("Exp C: Free Diffusion vs Intrinsic Diffusivity $D_0$")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("b-value ($10^3$ s/mm²)")
    ax2.set_ylabel("Normalized Signal ($S / S_0$)")
    ax2.set_title(f"Exp C: Restricted Cylinder (Perp, $R={radius_um:g}\\,\\mu$m) vs $D_0$")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_experiment_d_diffusion_time(
    bvals_mm2_s: np.ndarray,
    deltas_ms: List[float],
    perp_by_delta: Dict[float, np.ndarray],
    adc_perp_by_delta: Dict[float, float],
    adc_parallel_by_delta: Dict[float, float],
    d0: float,
    radius_um: float,
    out_path: Path,
) -> Path:
    """Plot Experiment D: Effect of diffusion time DELTA on signal and ADC."""
    _apply_style()
    b_1e3 = bvals_mm2_s / 1e3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    cmap = plt.cm.viridis(np.linspace(0.15, 0.9, len(deltas_ms)))

    for col, d_ms in zip(cmap, deltas_ms):
        sig = perp_by_delta[d_ms]
        ax1.plot(b_1e3, np.log(np.clip(sig, 1e-12, None)), "o-", lw=1.6, ms=4, color=col, label=f"$\\Delta = {d_ms:g}$ ms")

    ax1.set_xlabel("b-value ($10^3$ s/mm²)")
    ax1.set_ylabel("$\\ln(S / S_0)$")
    ax1.set_title(f"Exp D: Log Attenuation vs Diffusion Time ($R={radius_um:g}\\,\\mu$m)")
    ax1.legend(fontsize=8)

    adcs_perp = [adc_perp_by_delta[d] * 1e9 for d in deltas_ms]
    adcs_par = [adc_parallel_by_delta[d] * 1e9 for d in deltas_ms]
    ax2.plot(deltas_ms, adcs_par, "^--", lw=1.6, ms=6, color="#2ca02c", label="Parallel ADC")
    ax2.plot(deltas_ms, adcs_perp, "s-", lw=2.0, ms=6, color="#d62728", label="Perpendicular ADC")
    ax2.axhline(d0 * 1e9, color="#444444", ls=":", lw=1.4, label=f"Intrinsic $D_0 = {d0*1e9:g}\\times 10^{{-9}}$")
    ax2.set_xlabel("Diffusion Time $\\Delta$ (ms)")
    ax2.set_ylabel("Estimated ADC ($10^{-9}$ m²/s)")
    ax2.set_title("Exp D: Time-Dependent ADC in Restricted Cylinder")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_adc_summary(
    radii_um: List[float],
    adc_vs_r: List[float],
    deltas_ms: List[float],
    adc_vs_delta: List[float],
    diffusivities: List[float],
    adc_free_vs_d0: List[float],
    adc_perp_vs_d0: List[float],
    d0_default: float,
    out_path: Path,
) -> Path:
    """Plot Phase 4 summary: ADC vs radius, diffusion time, and intrinsic diffusivity."""
    _apply_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.3))

    ax1.plot(radii_um, np.array(adc_vs_r) * 1e9, "o-", lw=2.0, ms=6.5, color="#7570b3", label="Perpendicular ADC")
    ax1.axhline(d0_default * 1e9, color="#444444", ls="--", lw=1.3, label="$D_0$")
    ax1.set_xlabel("Cylinder Radius $R$ ($\\mu$m)")
    ax1.set_ylabel("ADC ($10^{-9}$ m²/s)")
    ax1.set_title("ADC vs Cylinder Radius")
    ax1.legend()

    ax2.plot(deltas_ms, np.array(adc_vs_delta) * 1e9, "s-", lw=2.0, ms=6.5, color="#d62728", label="Perpendicular ADC")
    ax2.set_xlabel("Diffusion Time $\\Delta$ (ms)")
    ax2.set_ylabel("ADC ($10^{-9}$ m²/s)")
    ax2.set_title("ADC vs Diffusion Time $\\Delta$")
    ax2.legend()

    d0_1e9 = np.array(diffusivities) * 1e9
    ax3.plot(d0_1e9, np.array(adc_free_vs_d0) * 1e9, "o-", lw=2.0, ms=6, color="#1f77b4", label="Free ADC")
    ax3.plot(d0_1e9, np.array(adc_perp_vs_d0) * 1e9, "s-", lw=2.0, ms=6, color="#ff7f0e", label="Cylinder Perp ADC")
    ax3.plot(d0_1e9, d0_1e9, ":", lw=1.3, color="#444444", label="Identity ($ADC = D_0$)")
    ax3.set_xlabel("Intrinsic Diffusivity $D_0$ ($10^{-9}$ m²/s)")
    ax3.set_ylabel("Estimated ADC ($10^{-9}$ m²/s)")
    ax3.set_title("ADC vs Intrinsic Diffusivity $D_0$")
    ax3.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
