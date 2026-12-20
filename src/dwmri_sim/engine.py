"""Simulation execution engine supporting Disimpy CUDA and Numba CPU fallback.

When a CUDA-capable NVIDIA GPU is available, `run_simulation` invokes
`disimpy.simulations.simulation` directly. On CPU-only environments (e.g., local
workstations without CUDA toolkit/GPU), `backend="auto"` transparently uses a
Numba-compiled parallel CPU implementation of Disimpy's exact discrete-time
Monte Carlo random-walk and boundary-reflection physics.
"""

import math
import os
import tempfile
from typing import Any, Dict, Optional, Tuple

import numba
import numpy as np
from disimpy import simulations as disimpy_simulations
from disimpy import utils as disimpy_utils
from numba import cuda

from .waveforms import GAMMA


def check_environment() -> Dict[str, Any]:
    """Inspect Python, Disimpy, Numba, and CUDA runtime availability."""
    import disimpy
    import matplotlib
    import scipy

    cuda_available = False
    gpu_name = None
    cuda_error = None
    try:
        cuda_available = bool(cuda.is_available())
        if cuda_available:
            gpu_name = cuda.get_current_device().name.decode("utf-8", errors="ignore")
    except Exception as exc:
        cuda_error = str(exc)

    return {
        "disimpy_version": getattr(disimpy, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "numba_version": numba.__version__,
        "matplotlib_version": matplotlib.__version__,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "cuda_error": cuda_error,
        "cpu_threads": numba.config.NUMBA_NUM_THREADS,
    }


def run_cuda_test_kernel() -> Dict[str, Any]:
    """Verify CUDA execution via a small vector-addition test kernel if available."""
    if not cuda.is_available():
        return {
            "executed": False,
            "reason": "CUDA device not available in current runtime",
        }

    @cuda.jit
    def _add_kernel(a, b, out):
        idx = cuda.grid(1)
        if idx < out.size:
            out[idx] = a[idx] + b[idx]

    n = 1024
    a = np.arange(n, dtype=np.float64)
    b = np.ones(n, dtype=np.float64) * 2.0
    d_a = cuda.to_device(a)
    d_b = cuda.to_device(b)
    d_out = cuda.device_array(n, dtype=np.float64)
    bs = 128
    gs = math.ceil(n / bs)
    _add_kernel[gs, bs](d_a, d_b, d_out)
    out = d_out.copy_to_host()
    ok = bool(np.allclose(out, a + b))
    return {"executed": True, "passed": ok, "n_elements": n}


def resolve_backend(backend: str = "auto") -> str:
    """Resolve execution backend ('disimpy' or 'cpu')."""
    backend = backend.lower()
    if backend not in {"auto", "disimpy", "cpu"}:
        raise ValueError(f"Unsupported backend '{backend}'; expected 'auto', 'disimpy', or 'cpu'")

    has_cuda = False
    try:
        has_cuda = bool(cuda.is_available())
    except Exception:
        has_cuda = False

    if backend == "disimpy":
        if not has_cuda:
            raise RuntimeError(
                "backend='disimpy' requested, but Numba did not detect a CUDA GPU. "
                "Use Google Colab with GPU runtime or backend='auto'/'cpu'."
            )
        return "disimpy"
    if backend == "cpu":
        return "cpu"
    return "disimpy" if has_cuda else "cpu"


# ---------------------------------------------------------------------------
# Numba-CPU parallel Monte Carlo kernels matching Disimpy's exact mathematics
# ---------------------------------------------------------------------------

@numba.njit
def _cpu_sample_unit_sphere():
    """Sample a 3D unit vector uniformly over the sphere (normal + normalize)."""
    while True:
        x = np.random.normal()
        y = np.random.normal()
        z = np.random.normal()
        norm = math.sqrt(x * x + y * y + z * z)
        if norm > 1e-15:
            return x / norm, y / norm, z / norm


@numba.njit
def _cpu_fill_circle(n_walkers: int, radius: float) -> np.ndarray:
    """Uniformly sample n_walkers points inside a 2D disk of given radius."""
    pts = np.zeros((n_walkers, 2), dtype=np.float64)
    r2 = radius * radius
    i = 0
    while i < n_walkers:
        y = (np.random.random() - 0.5) * 2.0 * radius
        z = (np.random.random() - 0.5) * 2.0 * radius
        if y * y + z * z < r2:
            pts[i, 0] = y
            pts[i, 1] = z
            i += 1
    return pts


@numba.njit(parallel=True)
def _cpu_sim_free(
    n_walkers: int,
    g_x: np.ndarray,
    g_y: np.ndarray,
    g_z: np.ndarray,
    step_l: float,
    dt: float,
    seed: int,
) -> np.ndarray:
    """Parallel CPU Monte Carlo simulation for free diffusion."""
    n_meas = g_x.shape[0]
    n_t = g_x.shape[1]
    signals = np.zeros(n_meas, dtype=np.float64)

    # Accumulate per-walker real signal contributions
    walker_cos = np.zeros((n_meas, n_walkers), dtype=np.float64)

    for w in numba.prange(n_walkers):
        np.random.seed(seed + w * 10007)
        px = 0.0
        py = 0.0
        pz = 0.0
        phases = np.zeros(n_meas, dtype=np.float64)
        for t in range(n_t):
            sx, sy, sz = _cpu_sample_unit_sphere()
            px += sx * step_l
            py += sy * step_l
            pz += sz * step_l
            for m in range(n_meas):
                phases[m] += GAMMA * dt * (g_x[m, t] * px + g_y[m, t] * py + g_z[m, t] * pz)
        for m in range(n_meas):
            walker_cos[m, w] = math.cos(phases[m])

    for m in range(n_meas):
        s = 0.0
        for w in range(n_walkers):
            s += walker_cos[m, w]
        signals[m] = s
    return signals


@numba.njit(parallel=True)
def _cpu_sim_cylinder(
    init_positions: np.ndarray,
    g_x: np.ndarray,
    g_y: np.ndarray,
    g_z: np.ndarray,
    step_l_init: float,
    dt: float,
    radius: float,
    R: np.ndarray,
    R_inv: np.ndarray,
    seed: int,
    max_iter: int = 1000,
    epsilon: float = 1e-13,
) -> Tuple[np.ndarray, int]:
    """Parallel CPU Monte Carlo simulation inside an infinite cylinder.

    Follows Disimpy's _cuda_step_cylinder algorithm:
    transforms walker position & step into the cylinder frame (x = cylinder axis),
    resolves elastic boundary reflections in the (y, z) cross-section, and
    transforms back to the lab frame for gradient phase accumulation.
    """
    n_walkers = init_positions.shape[0]
    n_meas = g_x.shape[0]
    n_t = g_x.shape[1]

    walker_cos = np.zeros((n_meas, n_walkers), dtype=np.float64)
    exceeded = np.zeros(n_walkers, dtype=np.int64)

    for w in numba.prange(n_walkers):
        np.random.seed(seed + w * 10007)
        px = init_positions[w, 0]
        py = init_positions[w, 1]
        pz = init_positions[w, 2]
        phases = np.zeros(n_meas, dtype=np.float64)

        for t in range(n_t):
            sx, sy, sz = _cpu_sample_unit_sphere()
            step_l = step_l_init

            # Rotate position and step to cylinder frame (cylinder axis = x)
            rx = R[0, 0] * px + R[0, 1] * py + R[0, 2] * pz
            ry = R[1, 0] * px + R[1, 1] * py + R[1, 2] * pz
            rz = R[2, 0] * px + R[2, 1] * py + R[2, 2] * pz

            dsx = R[0, 0] * sx + R[0, 1] * sy + R[0, 2] * sz
            dsy = R[1, 0] * sx + R[1, 1] * sy + R[1, 2] * sz
            dsz = R[2, 0] * sx + R[2, 1] * sy + R[2, 2] * sz

            iter_idx = 0
            while step_l > 0.0 and iter_idx < max_iter:
                iter_idx += 1
                A = dsy * dsy + dsz * dsz
                if A <= 1e-30:
                    break
                B = 2.0 * (ry * dsy + rz * dsz)
                C = ry * ry + rz * rz - radius * radius
                disc = B * B - 4.0 * A * C
                if disc < 0.0:
                    disc = 0.0
                d = (-B + math.sqrt(disc)) / (2.0 * A)
                if 0.0 < d < step_l:
                    iy = ry + d * dsy
                    iz = rz + d * dsz
                    # Inward normal in (x, y, z) cylinder frame
                    n_len = math.sqrt(iy * iy + iz * iz)
                    ny = -iy / n_len
                    nz = -iz / n_len

                    # Vector from r0 to intersection in cylinder frame
                    vx = d * dsx
                    vy = iy - ry
                    vz = iz - rz
                    dp = vy * ny + vz * nz  # nx == 0
                    if dp > 0.0:
                        ny = -ny
                        nz = -nz
                        dp = vy * ny + vz * nz

                    # Reflected direction
                    rsx = vx
                    rsy = vy - 2.0 * dp * ny
                    rsz = vz - 2.0 * dp * nz
                    sn = math.sqrt(rsx * rsx + rsy * rsy + rsz * rsz)
                    dsx = rsx / sn
                    dsy = rsy / sn
                    dsz = rsz / sn

                    # Update position slightly inside boundary
                    rx = rx + d * (vx / d if d > 0.0 else dsx)
                    ry = iy + epsilon * ny
                    rz = iz + epsilon * nz
                    step_l -= d + epsilon
                else:
                    break

            if iter_idx >= max_iter:
                exceeded[w] = 1

            # Rotate back to lab frame
            ux = R_inv[0, 0] * dsx + R_inv[0, 1] * dsy + R_inv[0, 2] * dsz
            uy = R_inv[1, 0] * dsx + R_inv[1, 1] * dsy + R_inv[1, 2] * dsz
            uz = R_inv[2, 0] * dsx + R_inv[2, 1] * dsy + R_inv[2, 2] * dsz

            lx = R_inv[0, 0] * rx + R_inv[0, 1] * ry + R_inv[0, 2] * rz
            ly = R_inv[1, 0] * rx + R_inv[1, 1] * ry + R_inv[1, 2] * rz
            lz = R_inv[2, 0] * rx + R_inv[2, 1] * ry + R_inv[2, 2] * rz

            px = lx + ux * step_l
            py = ly + uy * step_l
            pz = lz + uz * step_l

            for m in range(n_meas):
                phases[m] += GAMMA * dt * (g_x[m, t] * px + g_y[m, t] * py + g_z[m, t] * pz)

        for m in range(n_meas):
            walker_cos[m, w] = math.cos(phases[m])

    signals = np.zeros(n_meas, dtype=np.float64)
    for m in range(n_meas):
        s = 0.0
        for w in range(n_walkers):
            s += walker_cos[m, w]
        signals[m] = s
    return signals, int(np.sum(exceeded))


@numba.njit
def _cpu_traj_free(
    n_walkers: int, n_t: int, step_l: float, seed: int
) -> np.ndarray:
    """Record full 3D trajectories (n_t + 1, n_walkers, 3) for free diffusion."""
    traj = np.zeros((n_t + 1, n_walkers, 3), dtype=np.float64)
    for w in range(n_walkers):
        np.random.seed(seed + w * 10007)
        px = 0.0
        py = 0.0
        pz = 0.0
        for t in range(n_t):
            sx, sy, sz = _cpu_sample_unit_sphere()
            px += sx * step_l
            py += sy * step_l
            pz += sz * step_l
            traj[t + 1, w, 0] = px
            traj[t + 1, w, 1] = py
            traj[t + 1, w, 2] = pz
    return traj


@numba.njit
def _cpu_traj_cylinder(
    init_positions: np.ndarray,
    n_t: int,
    step_l_init: float,
    radius: float,
    R: np.ndarray,
    R_inv: np.ndarray,
    seed: int,
    max_iter: int = 1000,
    epsilon: float = 1e-13,
) -> np.ndarray:
    """Record full 3D trajectories (n_t + 1, n_walkers, 3) inside an infinite cylinder."""
    n_walkers = init_positions.shape[0]
    traj = np.zeros((n_t + 1, n_walkers, 3), dtype=np.float64)
    traj[0, :, :] = init_positions

    for w in range(n_walkers):
        np.random.seed(seed + w * 10007)
        px = init_positions[w, 0]
        py = init_positions[w, 1]
        pz = init_positions[w, 2]

        for t in range(n_t):
            sx, sy, sz = _cpu_sample_unit_sphere()
            step_l = step_l_init

            rx = R[0, 0] * px + R[0, 1] * py + R[0, 2] * pz
            ry = R[1, 0] * px + R[1, 1] * py + R[1, 2] * pz
            rz = R[2, 0] * px + R[2, 1] * py + R[2, 2] * pz

            dsx = R[0, 0] * sx + R[0, 1] * sy + R[0, 2] * sz
            dsy = R[1, 0] * sx + R[1, 1] * sy + R[1, 2] * sz
            dsz = R[2, 0] * sx + R[2, 1] * sy + R[2, 2] * sz

            iter_idx = 0
            while step_l > 0.0 and iter_idx < max_iter:
                iter_idx += 1
                A = dsy * dsy + dsz * dsz
                if A <= 1e-30:
                    break
                B = 2.0 * (ry * dsy + rz * dsz)
                C = ry * ry + rz * rz - radius * radius
                disc = B * B - 4.0 * A * C
                if disc < 0.0:
                    disc = 0.0
                d = (-B + math.sqrt(disc)) / (2.0 * A)
                if 0.0 < d < step_l:
                    iy = ry + d * dsy
                    iz = rz + d * dsz
                    n_len = math.sqrt(iy * iy + iz * iz)
                    ny = -iy / n_len
                    nz = -iz / n_len
                    vx = d * dsx
                    vy = iy - ry
                    vz = iz - rz
                    dp = vy * ny + vz * nz
                    if dp > 0.0:
                        ny = -ny
                        nz = -nz
                        dp = vy * ny + vz * nz
                    rsx = vx
                    rsy = vy - 2.0 * dp * ny
                    rsz = vz - 2.0 * dp * nz
                    sn = math.sqrt(rsx * rsx + rsy * rsy + rsz * rsz)
                    dsx = rsx / sn
                    dsy = rsy / sn
                    dsz = rsz / sn
                    rx = rx + vx
                    ry = iy + epsilon * ny
                    rz = iz + epsilon * nz
                    step_l -= d + epsilon
                else:
                    break

            ux = R_inv[0, 0] * dsx + R_inv[0, 1] * dsy + R_inv[0, 2] * dsz
            uy = R_inv[1, 0] * dsx + R_inv[1, 1] * dsy + R_inv[1, 2] * dsz
            uz = R_inv[2, 0] * dsx + R_inv[2, 1] * dsy + R_inv[2, 2] * dsz

            lx = R_inv[0, 0] * rx + R_inv[0, 1] * ry + R_inv[0, 2] * rz
            ly = R_inv[1, 0] * rx + R_inv[1, 1] * ry + R_inv[1, 2] * rz
            lz = R_inv[2, 0] * rx + R_inv[2, 1] * ry + R_inv[2, 2] * rz

            px = lx + ux * step_l
            py = ly + uy * step_l
            pz = lz + uz * step_l

            traj[t + 1, w, 0] = px
            traj[t + 1, w, 1] = py
            traj[t + 1, w, 2] = pz
    return traj


# ---------------------------------------------------------------------------
# Public Simulation API
# ---------------------------------------------------------------------------

def _fill_circle_np(n_walkers, radius, seed):
    rng = np.random.default_rng(int(seed))
    r = radius * np.sqrt(rng.random(n_walkers))   # توزيع منتظم جوه الدايرة
    th = 2 * np.pi * rng.random(n_walkers)
    return np.column_stack((r * np.cos(th), r * np.sin(th)))

def run_simulation(
    n_walkers: int,
    diffusivity: float,
    gradient: np.ndarray,
    dt: float,
    substrate,
    seed: int = 123,
    backend: str = "auto",
    quiet: bool = True,
) -> Tuple[np.ndarray, str]:
    """Run Monte Carlo DW-MRI simulation and return normalized signal S/S0.

    Returns
    -------
    normalized_signals : np.ndarray
        Normalized signal S / n_walkers of shape (n_measurements,).
    used_backend : str
        'disimpy' (CUDA GPU) or 'cpu' (Numba CPU).
    """
    used_backend = resolve_backend(backend)

    if used_backend == "disimpy":
        raw_signals = disimpy_simulations.simulation(
            n_walkers=int(n_walkers),
            diffusivity=float(diffusivity),
            gradient=np.asarray(gradient, dtype=np.float64),
            dt=float(dt),
            substrate=substrate,
            seed=int(seed),
            quiet=quiet,
        )
        return raw_signals / float(n_walkers), used_backend

    # CPU backend
    step_l = math.sqrt(6.0 * float(diffusivity) * float(dt))
    g_x = np.ascontiguousarray(gradient[:, :, 0], dtype=np.float64)
    g_y = np.ascontiguousarray(gradient[:, :, 1], dtype=np.float64)
    g_z = np.ascontiguousarray(gradient[:, :, 2], dtype=np.float64)

    if substrate.type == "free":
        raw_signals = _cpu_sim_free(
            int(n_walkers), g_x, g_y, g_z, step_l, float(dt), int(seed)
        )
    elif substrate.type == "cylinder":
        R = disimpy_utils.vec2vec_rotmat(substrate.orientation, np.array([1.0, 0.0, 0.0]))
        R_inv = np.linalg.inv(R)
        positions = np.zeros((int(n_walkers), 3), dtype=np.float64)
        positions[:, 1:3] = _fill_circle_np(int(n_walkers), float(substrate.radius), seed)
        positions = np.matmul(R_inv, positions.T).T
        raw_signals, n_exc = _cpu_sim_cylinder(
            np.ascontiguousarray(positions, dtype=np.float64),
            g_x,
            g_y,
            g_z,
            step_l,
            float(dt),
            float(substrate.radius),
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(R_inv, dtype=np.float64),
            int(seed),
        )
        if n_exc > 0:
            import warnings
            warnings.warn(f"Max boundary reflection iterations exceeded for {n_exc} walkers.")
    else:
        raise ValueError(f"CPU fallback supports 'free' and 'cylinder' substrates, got '{substrate.type}'")

    return raw_signals / float(n_walkers), used_backend


def run_simulation_with_trajectories(
    n_walkers: int,
    diffusivity: float,
    gradient: np.ndarray,
    dt: float,
    substrate,
    seed: int = 123,
    backend: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Run simulation and return (normalized_signals, trajectories, used_backend).

    trajectories has shape (n_t + 1, n_walkers, 3) in meters.
    """
    used_backend = resolve_backend(backend)

    if used_backend == "disimpy":
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            traj_path = tmp.name
        try:
            raw_signals = disimpy_simulations.simulation(
                n_walkers=int(n_walkers),
                diffusivity=float(diffusivity),
                gradient=np.asarray(gradient, dtype=np.float64),
                dt=float(dt),
                substrate=substrate,
                seed=int(seed),
                traj=traj_path,
                quiet=True,
            )
            arr = np.loadtxt(traj_path)
            trajectories = arr.reshape((arr.shape[0], int(n_walkers), 3))
        finally:
            if os.path.exists(traj_path):
                os.remove(traj_path)
        return raw_signals / float(n_walkers), trajectories, used_backend

    # CPU backend: compute both signal and full trajectory
    norm_signals, _ = run_simulation(
        n_walkers=n_walkers,
        diffusivity=diffusivity,
        gradient=gradient,
        dt=dt,
        substrate=substrate,
        seed=seed,
        backend="cpu",
        quiet=True,
    )
    step_l = math.sqrt(6.0 * float(diffusivity) * float(dt))
    n_t = gradient.shape[1]

    if substrate.type == "free":
        trajectories = _cpu_traj_free(int(n_walkers), int(n_t), step_l, int(seed))
    elif substrate.type == "cylinder":
        R = disimpy_utils.vec2vec_rotmat(substrate.orientation, np.array([1.0, 0.0, 0.0]))
        R_inv = np.linalg.inv(R)
        positions = np.zeros((int(n_walkers), 3), dtype=np.float64)
        positions[:, 1:3] = _fill_circle_np(int(n_walkers), float(substrate.radius), seed)
        positions = np.matmul(R_inv, positions.T).T
        trajectories = _cpu_traj_cylinder(
            np.ascontiguousarray(positions, dtype=np.float64),
            int(n_t),
            step_l,
            float(substrate.radius),
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(R_inv, dtype=np.float64),
            int(seed),
        )
    else:
        raise ValueError(f"Unsupported substrate '{substrate.type}'")

    return norm_signals, trajectories, used_backend


def verify_cylinder_confinement(
    trajectories: np.ndarray,
    radius_m: float,
    axis: np.ndarray = np.array([1.0, 0.0, 0.0]),
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Verify that all walker positions remain inside the cylinder boundary.

    Computes perpendicular radial distance r_perp = ||r - (r . u) u|| at all time steps.
    """
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    axial = np.einsum("ijk,k->ij", trajectories, u)
    r_parallel = axial[..., np.newaxis] * u[np.newaxis, np.newaxis, :]
    r_perp = trajectories - r_parallel
    radial_distances = np.linalg.norm(r_perp, axis=2)
    max_r = float(np.max(radial_distances))
    violations = int(np.sum(radial_distances > (radius_m + tol)))
    return {
        "radius_m": float(radius_m),
        "max_radial_distance_m": max_r,
        "max_relative_radius": max_r / float(radius_m),
        "total_samples": int(radial_distances.size),
        "violations": violations,
        "all_confined": violations == 0,
        "radial_distances": radial_distances,
    }
