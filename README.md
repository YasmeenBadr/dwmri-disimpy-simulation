# Diffusion-Weighted MRI Simulation Using Disimpy
**Monte Carlo Modelling of Restricted Diffusion in Tissue Microstructures**

- **Course:** Medical Imaging I (SBE 4120 / SBEG 473)
- **Team Members:**
  - **Salma Ali Ibrahim** — Environment setup, PGSE waveforms, Stejskal–Tanner free-diffusion validation, convergence analysis (`notebooks/01_setup_and_baseline_validation.ipynb`)
  - **Raghad Abdelhameed** — Cylindrical substrate modeling, orientation experiments, 3D/2D trajectory visualization & confinement verification (`notebooks/02_substrates_and_trajectories.ipynb`)
  - **Yasmeen Badr** — Parametric sensitivity sweeps: cylinder radius $R$, intrinsic diffusivity $D_0$, and diffusion time $\Delta$ (`notebooks/03_parametric_sweeps.ipynb`)
  - **Malak Saad** — Quantitative analysis: RMSE benchmarking, low-$b$ log-linear ADC estimation, and result synthesis (`notebooks/04_quantitative_analysis_and_results.ipynb`)

---

## Project Structure

```text
dwmri-disimpy-simulation/
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/dwmri_sim/
│   ├── __init__.py
│   ├── config.py          # Default PGSE, physical, and sweep parameters
│   ├── waveforms.py       # Disimpy PGSE generator, analytical b-value & Stejskal-Tanner
│   ├── substrates.py      # Disimpy free & infinite cylinder substrate builders
│   ├── engine.py          # Disimpy CUDA runner + Numba CPU parallel fallback & trajectory tracker
│   ├── analysis.py        # RMSE, low-b log-linear ADC fit, Van Gelderen cylinder analytical model
│   ├── visualization.py   # Matplotlib figures for Phases 1-4
│   └── experiments.py     # Orchestration for Phases 1-4 (CSVs, metrics.json, PNGs)
├── scripts/
│   └── run_all.py         # CLI entry point (--quick, --backend auto|disimpy|cpu, --phases)
├── notebooks/
│   ├── 01_setup_and_baseline_validation.ipynb
│   ├── 02_substrates_and_trajectories.ipynb
│   ├── 03_parametric_sweeps.ipynb
│   ├── 04_quantitative_analysis_and_results.ipynb
│   └── 05_run_on_colab_gpu.ipynb
├── tests/
│   ├── test_waveforms_and_analysis.py
│   └── test_simulation_physics.py
└── results/
    ├── metrics.json
    ├── data/              # CSV datasets & .npy trajectory arrays
    └── figures/           # 9 PNG figures
```

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

> **Pinned versions:** the project uses `disimpy==0.3.0` and `numpy<2.4`. Disimpy 0.4.0 requires CUDA libraries at import time, and Disimpy 0.3.0 is incompatible with NumPy 2.4+ (`np.trapz` was removed).

> **Execution Backends (`--backend auto|disimpy|cpu`):**
> - `disimpy`: runs the Monte Carlo simulation on the GPU with **`disimpy.simulations.simulation`** (requires an NVIDIA GPU, e.g. a Google Colab T4 runtime). It raises an error if no GPU is available.
> - `cpu`: a Numba `@njit(parallel=True)` CPU re-implementation of Disimpy's discrete-time 3D random walk ($l = \sqrt{6 D \, dt}$), rotated-frame line-circle boundary reflection ($\epsilon = 10^{-13}$), and PGSE phase integration. It is used for local development and as a cross-check of the Disimpy results.
> - `auto`: uses `disimpy` if a CUDA GPU is detected, otherwise silently falls back to `cpu`.

### 2. Run Tests

```bash
pytest -v
```

### 3. Run the Full Simulation Pipeline

```bash
# GPU run with Disimpy (Google Colab, see notebooks/05_run_on_colab_gpu.ipynb)
python scripts/run_all.py --backend disimpy --n-walkers 20000 --n-t 1000

# CPU run
python scripts/run_all.py --backend cpu --n-walkers 20000 --n-t 1000

# Fast smoke test
python scripts/run_all.py --quick
```

---

## Key Quantitative Results

All results in `results/` were generated with **Disimpy 0.3.0 on a Google Colab GPU** (`backend = disimpy`), with `N = 20,000` walkers, `n_t = 1,000` time steps, $\delta = 10$ ms, $\Delta = 30$ ms, $D_0 = 2.0\times10^{-9}\ \text{m}^2/\text{s}$, seed 123.

| Experiment / Check | Metric | Observed Value |
| --- | --- | --- |
| **Phase 1: Free Diffusion Baseline** | RMSE vs Stejskal–Tanner ($b=0\text{--}3000\text{ s/mm}^2$) | `0.00184` |
| **Phase 1: Free Diffusion ADC** | Low-$b$ fit ($b \le 1000\text{ s/mm}^2$, $D_0 = 2.0\times 10^{-9}\text{ m}^2/\text{s}$) | `2.010e-9 m²/s` ($R^2 = 0.99998$) |
| **Phase 1: Walker Convergence** | RMSE at $N = 1{,}000 \to 5{,}000 \to 10{,}000 \to 25{,}000 \to 50{,}000 \to 100{,}000$ | `0.00480 → 0.00436 → 0.00315 → 0.00121 → 0.00093 → 0.00092` |
| **Phase 2: Cylinder Confinement** | Max $r_\perp / R$ over $25\times 1{,}000$ steps ($R=2.5\,\mu\text{m}$) | `0.99993` (`0` violations) |
| **Exp A: Cylinder Parallel** | RMSE vs Stejskal–Tanner / Estimated $\text{ADC}_\parallel$ | `0.00184` / `2.010e-9 m²/s` |
| **Exp A: Cylinder Perpendicular** | RMSE vs Van Gelderen analytical / Estimated $\text{ADC}_\perp$ | `2.72e-5` / `9.71e-12 m²/s` |
| **Exp B: Radius Sweep ($R$)** | $\text{ADC}_\perp$ for $R = 1.0, 2.5, 5.0, 10.0\,\mu\text{m}$ | `2.56e-13, 9.71e-12, 1.14e-10, 6.55e-10 m²/s` |
| **Exp C: Diffusivity Sweep ($D_0$)** | $\text{ADC}_\perp$ ($R=2.5\,\mu\text{m}$) for $D_0 = 0.5, 1.0, 2.0, 3.0\times 10^{-9}$ | `2.83e-11, 1.76e-11, 9.71e-12, 6.64e-12 m²/s` |
| **Exp D: Diffusion Time ($\Delta$)** | $\text{ADC}_\perp$ for $\Delta = 15, 20, 30, 50, 80, 120\text{ ms}$ | `2.22e-11 → 1.56e-11 → 9.71e-12 → 5.50e-12 → 3.42e-12 → 2.22e-12 m²/s` |

### Cross-check: Disimpy GPU vs. Numba CPU engine

The same pipeline (same seed and parameters) was also run with the CPU re-implementation. The two backends agree to within about 1.5% on all perpendicular ADC values:

| Metric | CPU engine | Disimpy (GPU) |
| --- | --- | --- |
| $\text{ADC}_\perp$, $R = 2.5\,\mu\text{m}$ | `9.67e-12` | `9.71e-12` |
| $\text{ADC}_\perp$, $R = 10\,\mu\text{m}$ | `6.46e-10` | `6.55e-10` |
| $\text{ADC}_\perp$, $\Delta = 120$ ms | `2.19e-12` | `2.22e-12` |
| RMSE vs Van Gelderen (perp.) | `4.16e-5` | `2.72e-5` |
| Free-diffusion ADC | `1.947e-9` | `2.010e-9` |

### Notes and limitations

- Results use a single random seed. The RMSE values of the convergence study fluctuate from run to run (the free-diffusion RMSE varies by roughly ±0.002 across seeds at $N = 20{,}000$), so the non-monotonic behaviour in the time-step convergence ($n_t$) is within sampling noise. Averaging over several seeds would be needed to draw firm conclusions.
- With $dt = 40\ \mu\text{s}$ and $D_0 = 2\times10^{-9}\ \text{m}^2/\text{s}$ the step length is about $0.7\ \mu\text{m}$, comparable to $R = 1\ \mu\text{m}$, so the ADC for $R = 1\ \mu\text{m}$ (`~2.6e-13`) is close to the numerical noise floor.
- The ADC is obtained from a zero-intercept log-linear least-squares fit of $\ln(S/S_0)$ vs $b$ over $b \le 1000\ \text{s/mm}^2$. The free-intercept slope is also stored in `metrics.json`.

---

## References

1. Kerkelä L, Nery F, Hall MG, Clark CA. *Disimpy: A massively parallel Monte Carlo simulator for generating diffusion-weighted MRI data in Python*. Journal of Open Source Software, 5(52), 2527 (2020).
2. Stejskal EO, Tanner JE. *Spin diffusion measurements: Spin echoes in the presence of a time-dependent field gradient*. J. Chem. Phys., 42(1), 288–292 (1965).
3. Van Gelderen P, DesPres D, van Zijl PCM, Moonen CTW. *Evaluation of restricted diffusion in cylinders. Phosphocreatine in rabbit leg muscle*. J. Magn. Reson. B, 103(3), 255–260 (1994).
4. Hall MG, Alexander DC. *Convergence and parameter choice for Monte-Carlo simulations of diffusion MRI*. IEEE Trans. Med. Imaging, 28(9), 1354–1364 (2009).