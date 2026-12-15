"""
Split conformal prediction, residual-normalised baseline, Jacobian
identifiability normalisation, and surface stress/sparsity helpers.
"""

import numpy as np
import torch

PNAMES = ["H", "nu", "rho"] + [f"xi_{i+1}" for i in range(8)]


def fit_split_conformal(theta_cal, true_cal, alpha=0.10):
    """Finite-sample split conformal half-widths qhat."""
    scores = np.abs(theta_cal - true_cal)
    n_cal = len(scores)
    q_lvl = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    return np.quantile(scores, q_lvl, axis=0)


def fit_residual(surfaces, theta, net, norm_stats, device):
    """Observable surface fit RMSE at recovered parameters."""
    lo, hi = norm_stats["lo"], norm_stats["hi"]
    iv_mu, iv_sd = norm_stats["iv_mu"], norm_stats["iv_sd"]
    z = torch.tensor(2.0 * (theta - lo) / (hi - lo) - 1.0, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = net(torch.clamp(z, -1.0, 1.0)).cpu().numpy() * iv_sd + iv_mu
    return np.sqrt(np.nanmean((pred - surfaces) ** 2, axis=1))


def compute_jacobian_se(theta, mask_2d, net, norm_stats, device, ridge=1e-8, chunk=256):
    """
    Cramer-Rao style relative standard errors SE_k = sqrt([(J^T J)^-1]_kk)
    restricted to observed cells, returned in raw parameter units.
    """
    lo, hi = norm_stats["lo"], norm_stats["hi"]
    iv_sd = norm_stats["iv_sd"]
    scale = (hi - lo) / 2.0

    theta = np.atleast_2d(theta)
    mask_2d = np.atleast_2d(mask_2d).astype(bool)
    n = len(theta)
    out = np.zeros((n, 11))

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        z = torch.tensor(
            2.0 * (theta[s:e] - lo) / (hi - lo) - 1.0, dtype=torch.float32, device=device
        ).clamp(-1.0, 1.0)

        J = torch.stack([
            torch.autograd.functional.jacobian(
                lambda zz: net(zz.unsqueeze(0)).squeeze(0), z[i], vectorize=True
            )
            for i in range(e - s)
        ]).cpu().numpy()

        J = J * iv_sd[None, :, None]  # undo per-cell output scaling

        for i in range(e - s):
            Ji = J[i][mask_2d[s + i]]
            A = Ji.T @ Ji + ridge * np.eye(11)
            try:
                d = np.clip(np.diag(np.linalg.inv(A)), 0.0, None)
            except np.linalg.LinAlgError:
                d = np.full(11, np.inf)
            out[s + i] = np.sqrt(d) * scale

    return out


def fit_jacobian_conformal(theta_cal, true_cal, se_cal, alpha=0.10):
    """Fits Jacobian-normalised conformal quantiles with a 5th-percentile SE floor."""
    floor = np.quantile(se_cal, 0.05, axis=0)
    sc_j = np.abs(theta_cal - true_cal) / (se_cal + floor)
    n_c = len(sc_j)
    q_lvl = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
    q_jac = np.quantile(sc_j, q_lvl, axis=0)
    return q_jac, floor


def predict_jacobian_intervals(theta_hat, se, q_jac, floor):
    """Returns (lower, upper, half_width) for Jacobian-normalised intervals."""
    half_width = q_jac[None, :] * (se + floor)
    return theta_hat - half_width, theta_hat + half_width, half_width


# --- Stress & Sparsity Helpers ---

def mask_wings(Y, n_pairs, n_mat=8, n_strike=11):
    out = Y.copy().reshape(-1, n_mat, n_strike)
    for p in range(n_pairs):
        out[:, :, p] = np.nan
        out[:, :, n_strike - 1 - p] = np.nan
    return out.reshape(len(Y), -1)


def mask_short_maturities(Y, n_mat_drop, n_mat=8, n_strike=11):
    out = Y.copy().reshape(-1, n_mat, n_strike)
    out[:, :n_mat_drop, :] = np.nan
    return out.reshape(len(Y), -1)


def add_vol_noise(Y, vol_pts, seed=0):
    rng = np.random.RandomState(seed)
    return Y + rng.normal(0.0, vol_pts / 100.0, Y.shape)
