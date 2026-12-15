"""
Same-GPU calibration speedup benchmark: Neural Surrogate (Adam) vs.
Direct Monte Carlo (Nelder-Mead) on a single Rough Bergomi surface.
"""

import time
import argparse
import numpy as np
import torch
from scipy.optimize import minimize

from src.simulation import RoughBergomiSimulator
from src.calibrate import load_surrogate


def run_benchmark(model_path, norm_path, mc_paths=5000, n_rep=10):
    net, norm_stats, device = load_surrogate(model_path, norm_path, width=256)
    sim = RoughBergomiSimulator(n_per_yr=800, device=device)

    lo, hi = norm_stats["lo"], norm_stats["hi"]
    iv_mu, iv_sd = norm_stats["iv_mu"], norm_stats["iv_sd"]

    theta_true = np.array([0.09, 2.0, -0.85, 0.030, 0.035, 0.040, 0.045, 0.048, 0.051, 0.054, 0.057])
    target = sim.price_surface(theta_true[0], theta_true[1], theta_true[2], theta_true[3:], n_paths=20000)
    mask = np.isfinite(target)

    tgt = torch.tensor(np.nan_to_num((target - iv_mu) / iv_sd, nan=0.0), dtype=torch.float32, device=device).unsqueeze(0)
    msk = torch.tensor(mask.astype(np.float32), device=device).unsqueeze(0)

    def calib_nn(n_step=1500, lr=0.05):
        z = torch.zeros(1, 11, device=device, requires_grad=True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(n_step):
            opt.zero_grad()
            loss = (((net(torch.clamp(z, -1.0, 1.0)) - tgt) ** 2) * msk).sum() / msk.sum()
            loss.backward()
            opt.step()
        zc = torch.clamp(z, -1.0, 1.0).detach().cpu().numpy()[0]
        return (zc + 1.0) / 2.0 * (hi - lo) + lo

    # Warmup & time surrogate calibration
    for _ in range(2):
        calib_nn(200)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(n_rep):
        calib_nn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_nn = (time.time() - t0) / n_rep

    # Single forward pass timing
    z1 = torch.zeros(1, 11, device=device)
    t0 = time.time()
    for _ in range(1000):
        with torch.no_grad():
            net(z1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_fwd = (time.time() - t0) / 1000

    # Monte Carlo pricing timing
    t0 = time.time()
    for _ in range(5):
        sim.price_surface(theta_true[0], theta_true[1], theta_true[2], theta_true[3:], n_paths=mc_paths)
    t_mc = (time.time() - t0) / 5

    # Count Nelder-Mead evaluations to convergence
    evals = {"n": 0}
    def obj_nn(zv):
        evals["n"] += 1
        zt = torch.tensor(np.clip(zv, -1, 1), dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            p = net(zt)
        return float((((p - tgt) ** 2) * msk).sum() / msk.sum())

    minimize(obj_nn, np.zeros(11), method="Nelder-Mead", options={"maxiter": 5000, "xatol": 1e-4, "fatol": 1e-8})
    t_mc_cal = evals["n"] * t_mc

    print(f"Pricing map speedup:      {t_mc / t_fwd:,.0f}x ({t_mc*1e3:.1f} ms vs {t_fwd*1e6:.1f} us)")
    print(f"Full calibration speedup: {t_mc_cal / t_nn:,.0f}x ({t_mc_cal:.1f} s vs {t_nn*1e3:.0f} ms)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="weights/v3_model_w256.pt")
    parser.add_argument("--norm", default="weights/v3_norm.npz")
    args = parser.parse_args()
    run_benchmark(args.model, args.norm)
