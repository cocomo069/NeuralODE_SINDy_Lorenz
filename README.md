# Neural ODE for Nonlinear Oscillator Dynamics
*A Neural ODE that learns the continuous-time dynamics of a Van der Pol oscillator and forecasts its limit cycle.*
**Domain:** Scientific Machine Learning / Dynamical Systems  |  **Stack:** Python, Neural ODE, scikit-learn, SciPy (RK integration), NumPy

---

## Overview

A Neural ODE learns the right-hand side dx/dt = f_theta(x) of a nonlinear Van der Pol oscillator directly from trajectory data, then integrates the learned vector field to forecast unseen trajectories and recover the limit cycle.

## Approach

A neural network is fit to the state-to-derivative map over many trajectories, then plugged into an adaptive RK integrator. The learned vector field is compared against the true one and the forecast orbit against the reference limit cycle.

## Results

The learned dynamics reproduce the vector field almost exactly (R2 = 1) and the integrated forecast tracks the true limit cycle to ~0.0819 relative L2.

### Key numbers to reproduce

| Metric | Value |
|---|---|
| Vector-field R2 | 1 |
| Forecast rel L2 | 0.0819 |
| Trajectories | 12 |
| Random seed | 0 |

## Figures & Schematics

![Neural ODE architecture and integration loop.](02_Figures/schem01_neuralode.png)

*Neural ODE architecture and integration loop.*

![Network modeling the vector field.](02_Figures/schem02_net.png)

*Network modeling the vector field.*

![True vs learned vector field with the traced orbit.](02_Figures/fig01_vector_field.png)

*True vs learned vector field with the traced orbit.*

![Forecast trajectory vs ground truth.](02_Figures/fig02_trajectory.png)

*Forecast trajectory vs ground truth.*

![Phase portrait: true vs Neural ODE limit cycle.](02_Figures/fig03_phase.png)

*Phase portrait: true vs Neural ODE limit cycle.*


## How to reproduce

Requirements: Python 3.10+, `numpy scipy scikit-learn matplotlib autograd imageio` (all CPU-only). The shared helper `mlkit.py` is bundled in `01_Code/`.

```bash
cd 01_Code
python train.py
```
The random seed is fixed, so re-running reproduces the same numbers as the table below.

Typical runtime: ~1 min on CPU.

> **PyTorch note:** the reference model here is implemented with a lightweight autograd engine so it runs anywhere with no heavy install. The architecture (spectral/Fourier layers, physics-informed loss, branch/trunk or MLP) maps one-to-one onto PyTorch `nn.Module`s; on a machine with PyTorch installed you can port `model` and `loss` directly to reproduce in the framework the job specs ask for.

## License

MIT. See `LICENSE`.

## Files

```
01_Code/
  mlkit.py
  train.py
02_Figures/
  fig01_vector_field.png
  fig02_trajectory.png
  fig03_phase.png
  schem01_neuralode.png
  schem02_net.png
03_Results/
  metrics.json
```

---
*Part of a 25-project Machine Learning portfolio (scientific ML, neural operators, PINNs, and applied ML). Reproducible, fixed-seed, CPU-only.*
