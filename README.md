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
MRI project/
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
│   └── 04_quantitative_analysis_and_results.ipynb
├── tests/
│   ├── test_waveforms_and_analysis.py
│   └── test_simulation_physics.py
└── results/
    ├── metrics.json
    ├── data/              # CSV datasets & .npy trajectory arrays
    └── figures/           # 9 publication-quality PNG figures
```

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

> **Execution Backends (`--backend auto|disimpy|cpu`):**
> - On **Google Colab with an NVIDIA GPU runtime** (or any machine with CUDA configured), `backend="auto"` automatically runs simulations on the GPU using **`disimpy.simulations.simulation`**.
> - On **CPU-only machines** where Numba CUDA cannot find a GPU/CUDA toolkit, `backend="auto"` transparently falls back to our Numba `@njit(parallel=True)` CPU engine implementing Disimpy's exact discrete-time 3D random walk ($l = \sqrt{6 D \, dt}$), rotated-frame line-circle boundary reflection ($\epsilon = 10^{-13}$), and PGSE phase integration.

### 2. Run Tests

```bash
pytest -v
```

### 3. Run the Full Simulation Pipeline

```bash
# Full run (20,000 walkers, 1,000 time steps, convergence up to 100,000 walkers)
python scripts/run_all.py --n-walkers 20000 --n-t 1000

# Fast smoke test
python scripts/run_all.py --quick
```

---

## Key Quantitative Results (`N = 20,000`, `n_t = 1,000`, `CPU` backend)

| Experiment / Check | Metric | Observed Value |
| --- | --- | --- |
| **Phase 1: Free Diffusion Baseline** | RMSE vs Stejskal–Tanner ($b=0\text{--}3000\text{ s/mm}^2$) | `0.00651` |
| **Phase 1: Free Diffusion ADC** | Low-$b$ fit ($b \le 1000\text{ s/mm}^2$, $D_0 = 2.0\times 10^{-9}\text{ m}^2/\text{s}$) | `1.947e-9 m²/s` ($R^2 = 0.99990$) |
| **Phase 1: Walker Convergence** | RMSE at $N=1{,}000 \to 10{,}000 \to 50{,}000$ | `0.01276 → 0.00334 → 0.00130` |
| **Phase 2: Cylinder Confinement** | Max $r_\perp / R$ over $25\times 1{,}000$ steps ($R=2.5\,\mu\text{m}$) | `0.999995` (`0` violations) |
| **Exp A: Cylinder Parallel** | RMSE vs Stejskal–Tanner / Estimated $\text{ADC}_\parallel$ | `0.00651` / `1.947e-9 m²/s` |
| **Exp A: Cylinder Perpendicular** | RMSE vs Van Gelderen analytical / Estimated $\text{ADC}_\perp$ | `4.16e-5` / `9.67e-12 m²/s` |
| **Exp B: Radius Sweep ($R$)** | $\text{ADC}_\perp$ for $R = 1.0, 2.5, 5.0, 10.0\,\mu\text{m}$ | `2.54e-13, 9.67e-12, 1.13e-10, 6.46e-10 m²/s` |
| **Exp C: Diffusivity Sweep ($D_0$)** | $\text{ADC}_\perp$ ($R=2.5\,\mu\text{m}$) for $D_0 = 0.5, 1.0, 2.0, 3.0\times 10^{-9}$ | `2.81e-11, 1.75e-11, 9.67e-12, 6.63e-12 m²/s` |
| **Exp D: Diffusion Time ($\Delta$)** | $\text{ADC}_\perp$ for $\Delta = 15, 20, 30, 50, 80, 120\text{ ms}$ | `2.20e-11 → 1.53e-11 → 9.66e-12 → 5.48e-12 → 3.33e-12 → 2.19e-12 m²/s` |

---

## References

1. Kerkelä L, Nery F, Hall MG, Clark CA. *Disimpy: A massively parallel Monte Carlo simulator for generating diffusion-weighted MRI data in Python*. Journal of Open Source Software, 5(52), 2527 (2020).
2. Stejskal EO, Tanner JE. *Spin diffusion measurements: Spin echoes in the presence of a time-dependent field gradient*. J. Chem. Phys., 42(1), 288–292 (1965).
3. Van Gelderen P, DesPres D, van Zijl PCM, Moonen CTW. *Evaluation of restricted diffusion in cylinders. Phosphocreatine in rabbit leg muscle*. J. Magn. Reson. B, 103(3), 255–260 (1994).
4. Hall MG, Alexander DC. *Convergence and parameter choice for Monte-Carlo simulations of diffusion MRI*. IEEE Trans. Med. Imaging, 28(9), 1354–1364 (2009).
