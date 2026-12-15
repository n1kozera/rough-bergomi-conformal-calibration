# Conformal Prediction for Rough Volatility: Neural Surrogate Calibration of the Rough Bergomi Model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/n1kozera/rough-bergomi-conformal-calibration/blob/main/notebooks/demo_calibration.ipynb) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A GPU-accelerated neural pricing surrogate and distribution-free uncertainty quantification layer for the **Rough Bergomi** stochastic volatility model, evaluated across 40,000 synthetic surfaces and 15 years of daily S&P 500 (SPX) option surfaces (2010–2024).

📄 **[Read the Full Dissertation (`paper/dissertation.pdf`)](paper/dissertation.pdf)**

---

## Headline Results

| Metric | Result | Benchmark / Context |
| :--- | :--- | :--- |
| **Surrogate Accuracy** | **0.321% MARE** | Beats Horvath et al. (<0.5%) on 1/12th the MC paths (5k vs. 60k) |
| **Calibration Speedup** | **417x** (15.9 min → 2.3 s) | Same-GPU (T4) benchmark; 996 h → 2.4 h across 3,757 SPX surfaces |
| **Marginal Coverage** | **89.2% – 90.4%** | Nominal 90% target across all 11 model parameters |
| **Conditional Spread ($H$)** | **7.8 pts → 1.9 pts** | Fixed-width vs. Jacobian-normalised conformal intervals |
| **SPX Empirical Fit** | **0.00209 median RMSE** | Inside typical \~0.002 SPX bid-ask spread (2010–2024) |
| **SPX Identifiability** | **3.6x – 9.2x wider** | Market strike sparsity leaves shape params ($H, \eta, \rho$) weakly constrained |

---

## Key Methodology & Findings

### 1. Independent Draws & Denoising-by-Regression

Fixing random seeds across parameter draws (Common Random Numbers) turns Monte Carlo noise into a deterministic function of $\theta$, producing a deceptively low 0.083% MARE against training labels vs. 1.58% against independent 100k-path references. Generating 40,000 Latin Hypercube surfaces with independent path draws and the McCrickerd–Pakkanen mixed variance-reduction estimator allows the neural surrogate to average out zero-mean label noise down to **0.321% MARE** (0.289% excluding extreme short-maturity wings).

![Label Denoising Comparison](figures/label_denoising.png)

### 2. Why Surface Fit Residuals Fail Under Market Sparsity

In production, market surfaces are sparse—deep out-of-the-money wings and ultra-short tenors are missing. Standard residual-normalised conformal scores fail backwards under grid masking: deleting maturities makes the remaining surface easier to fit (driving residuals *down* from 0.00181 to 0.00061) while destroying parameter identifiability (collapsing $\xi_1$ coverage from 90.4% to 9.6%).

![Residual Breakdown Under Sparsity](figures/residual_breakdown.png)

### 3. Jacobian Identifiability Normalisation

To align conformal intervals with local parameter observability, nonconformity scores are normalised by the Cramér–Rao style relative standard error restricted to observed market cells $M$:

$$
s_k(Y, \theta) = \frac{|\hat{\theta}_k - \theta_k|}{\text{SE}_k(\hat{\theta}, M) + \epsilon_k}, \qquad \text{SE}_k(\hat{\theta}, M) = \sqrt{\left[(J_M(\hat{\theta})^\top J_M(\hat{\theta}) + \lambda I)^{-1}\right]_{kk}}
$$

* Cuts conditional coverage spread across $H$ regimes from **7.8 to 1.9 percentage points**.
* Restores $\xi_1$ coverage under maturity truncation from **9.6% to 96.3%** by automatically widening intervals when constraining cells disappear.

![Jacobian Conditional Coverage](figures/jacobian_coverage.png)

### 4. Empirical Application: 15 Years of SPX Option Surfaces (2010–2024)

Calibrating across 3,757 daily OptionMetrics SPX surfaces yields a median fit RMSE of **0.00209** (within the \~0.002 bid-ask spread) and confirms rough volatility ($H < 0.25$ on 86.2% of trading days, median $H = 0.146$). Because market strike coverage spans roughly 39% of the theoretical $8 \times 11$ grid, Jacobian conformal intervals reveal that empirical shape parameters $(H, \eta, \rho)$ are **3.6x to 9.2x less constrained** than on complete synthetic grids.

![15-Year SPX Hurst Parameter with Conformal Bands](figures/spx_hurst_conformal.png)

---

## Repository Structure

```text
rough-bergomi-conformal-calibration/
├── LICENSE
├── README.md
├── requirements.txt
├── paper/
│   └── dissertation.pdf             # Full dissertation PDF
├── figures/                         # Figures displayed above
├── notebooks/
│   └── demo_calibration.ipynb       # Interactive Colab demo notebook
├── src/
│   ├── __init__.py
│   ├── simulation.py                # GPU hybrid scheme & mixed variance-reduction pricer
│   ├── surrogate.py                 # HorvathNet (ELU) architecture & masked MSE training
│   ├── calibrate.py                 # Batched multi-start Adam calibration
│   ├── conformal.py                 # Split conformal, Jacobian SE & stress/sparsity tests
│   ├── spx_pipeline.py              # OptionMetrics cubic-spline / total-variance interpolation
│   └── benchmark.py                 # Same-GPU Surrogate vs. Monte Carlo speedup benchmark
└── weights/
    ├── v3_model_w256.pt             # Pretrained width-256 surrogate weights
    ├── v3_norm.npz                  # Training split normalisation statistics
    ├── v3_conformal.npz             # Fixed split conformal quantiles
    └── v3_jacobian.npz              # Jacobian conformal quantiles & SE floor
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/n1kozera/rough-bergomi-conformal-calibration.git
cd rough-bergomi-conformal-calibration
pip install -r requirements.txt

# Clone Ryan McCrickerd's rough_bergomi utilities if running src/simulation.py or src/benchmark.py
git clone https://github.com/ryanmccrickerd/rough_bergomi.git
export PYTHONPATH=$PYTHONPATH:$(pwd)/rough_bergomi
```

### 2. Run Calibration & Conformal Uncertainty Demo

Open [`notebooks/demo_calibration.ipynb`](notebooks/demo_calibration.ipynb) directly in Google Colab, or run the Python modules locally:

```python
import numpy as np
from src.calibrate import load_surrogate, calibrate_surfaces
from src.conformal import compute_jacobian_se, predict_jacobian_intervals

# Load pretrained surrogate and Jacobian conformal quantiles
net, norm_stats, device = load_surrogate("weights/v3_model_w256.pt", "weights/v3_norm.npz")
jac = np.load("weights/v3_jacobian.npz")

# Calibrate a batch of (n, 88) implied volatility surfaces (NaNs supported for missing cells)
theta_hat = calibrate_surfaces(surfaces, net, norm_stats, device)

# Compute 90% Jacobian-normalised conformal bounds
se = compute_jacobian_se(theta_hat, np.isfinite(surfaces), net, norm_stats, device)
lower, upper, half_width = predict_jacobian_intervals(theta_hat, se, jac["q_jac"], jac["floor"])
```

### 3. Reproduce Synthetic Pipeline & Benchmarks

```bash
# 1. Generate 40,000 synthetic surfaces on GPU
python -m src.simulation --out data/rbergomi_v3.npz --n-samples 40000 --n-paths 5000

# 2. Train the neural surrogate
python -m src.surrogate --data data/rbergomi_v3.npz --weights-dir weights --width 256

# 3. Run the same-GPU Surrogate vs. Monte Carlo speedup benchmark
python -m src.benchmark --model weights/v3_model_w256.pt --norm weights/v3_norm.npz
```

*Data Note: Empirical SPX option surfaces were sourced from OptionMetrics IvyDB US via WRDS and cannot be redistributed under licensing terms. All synthetic generation, surrogate training, conformal calibration, and benchmarking code is fully reproducible.*

---

## References

* Bayer, C., Friz, P., & Gatheral, J. (2016). Pricing under rough volatility. *Quantitative Finance*, 16(6), 887–904.
* Bennedsen, M., Lunde, A., & Pakkanen, M. S. (2017). Hybrid scheme for Brownian semistationary processes. *Finance and Stochastics*, 21(4), 931–965.
* Horvath, B., Muguruza, A., & Tomas, M. (2021). Deep learning volatility: a deep neural network perspective on pricing and calibration in (rough) volatility models. *Quantitative Finance*, 21(1), 11–27.
* McCrickerd, R., & Pakkanen, M. S. (2018). Turbocharging Monte Carlo pricing for the rough Bergomi model. *Quantitative Finance*, 18(11), 1877–1886.
* Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111.
