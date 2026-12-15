"""
GPU-accelerated Rough Bergomi simulation using the Bennedsen-Lunde-Pakkanen
hybrid scheme and McCrickerd-Pakkanen mixed variance-reduction estimator.
"""

import os
import argparse
import numpy as np
import torch
from scipy.stats import qmc
from scipy.signal import fftconvolve
from tqdm import tqdm

try:
    from utils import g, b, bs, bsinv, cov
except ImportError as exc:
    raise ImportError(
        "Could not import McCrickerd's rbergomi utilities (utils.py). "
        "Clone https://github.com/ryanmccrickerd/rough_bergomi and add it to PYTHONPATH."
    ) from exc

# Pricing grid (Horvath et al., 2021)
MATURITIES = np.array([0.1, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.0])
STRIKES = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
K_ROW = STRIKES[np.newaxis, :]

T_MAX = float(MATURITIES[-1])
N_MAT = len(MATURITIES)
N_STRIKE = len(STRIKES)
N_OUTPUT = N_MAT * N_STRIKE  # 88

# Parameter sampling bounds: [H, nu, rho, xi_1, ..., xi_8]
L_BOUNDS = np.array([0.025, 0.5, -0.95] + [0.01] * N_MAT)
U_BOUNDS = np.array([0.450, 4.0, -0.10] + [0.16] * N_MAT)
N_INPUT = len(L_BOUNDS)  # 11

_EDGES = np.concatenate([[0.0], MATURITIES])
_W = 2.0 * (STRIKES > 1.0) - 1.0  # +1 call, -1 put
_INTRIN = np.maximum(_W * (1.0 - STRIKES), 0.0)
_UPPER = np.where(STRIKES > 1.0, 1.0, STRIKES)


def y_fast_cpu(rb, dW):
    """Vectorised Volterra convolution replacing the per-path loop in rbergomi.Y()."""
    s, a, n_paths = rb.s, rb.a, rb.N
    Y1 = np.zeros((n_paths, 1 + s))
    Y1[:, 1:] = dW[:, :, 1]
    G = np.zeros(1 + s)
    k = np.arange(2, 1 + s)
    G[2:] = g(b(k, a) / rb.n, a)
    GX = fftconvolve(dW[:, :, 0], G[np.newaxis, :], mode="full", axes=1)
    return np.sqrt(2 * a + 1) * (Y1 + GX[:, : 1 + s])


class RoughBergomiSimulator:
    def __init__(self, n_per_yr=800, device=None, dtype=torch.float32):
        self.n_per_yr = n_per_yr
        self.n_total_steps = int(n_per_yr * T_MAX)
        self.mat_idx = np.round(MATURITIES * n_per_yr).astype(int)
        assert self.mat_idx[-1] == self.n_total_steps

        t_grid = np.linspace(0.0, T_MAX, 1 + self.n_total_steps)
        self._seg = np.clip(np.searchsorted(_EDGES, t_grid, side="left") - 1, 0, N_MAT - 1)

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self._kcache = {}

    def _get_kernel(self, a):
        n, s = self.n_per_yr, self.n_total_steps
        key = (round(float(a), 12), n, s)
        if key not in self._kcache:
            G = np.zeros(1 + s)
            k = np.arange(2, 1 + s)
            G[2:] = g(b(k, a) / n, a)

            nfft = 1
            while nfft < (1 + s) + s - 1:
                nfft *= 2

            Gf = torch.fft.rfft(torch.tensor(G, device=self.device, dtype=self.dtype), n=nfft)
            Lc = torch.tensor(np.linalg.cholesky(cov(a, n)), device=self.device, dtype=self.dtype)
            t = torch.linspace(0.0, s / n, 1 + s, device=self.device, dtype=self.dtype)
            tp = (t ** (2 * a + 1)).unsqueeze(0)

            self._kcache[key] = (Gf, nfft, Lc, tp)
        return self._kcache[key]

    def simulate_gpu(self, H, nu, rho, xi_vec, n_paths=5000):
        """Returns QV and S1 at the 8 maturities, shape (n_paths, 8), float64 numpy."""
        a = float(H) - 0.5
        s = self.n_total_steps
        dt = 1.0 / self.n_per_yr

        Gf, nfft, Lc, tp = self._get_kernel(a)

        z = torch.randn(n_paths, s, 2, device=self.device, dtype=self.dtype)
        dW1 = z @ Lc.T

        Xf = torch.fft.rfft(dW1[:, :, 0], n=nfft, dim=1)
        GX = torch.fft.irfft(Xf * Gf.unsqueeze(0), n=nfft, dim=1)[:, : 1 + s]

        Y = torch.zeros(n_paths, 1 + s, device=self.device, dtype=self.dtype)
        Y[:, 1:] = dW1[:, :, 1]
        Y = float(np.sqrt(2 * a + 1)) * (Y + GX)

        xi_t = torch.tensor(np.asarray(xi_vec)[self._seg], device=self.device, dtype=self.dtype).unsqueeze(0)
        V = xi_t * torch.exp(float(nu) * Y - 0.5 * float(nu) ** 2 * tp)

        incr = float(rho) * torch.sqrt(V[:, :-1]) * dW1[:, :, 0] - 0.5 * float(rho) ** 2 * V[:, :-1] * dt
        S1 = torch.ones(n_paths, 1 + s, device=self.device, dtype=self.dtype)
        S1[:, 1:] = torch.exp(torch.cumsum(incr, dim=1))

        qv = torch.cumsum(V[:, :-1], dim=1) * dt
        idx = torch.as_tensor(self.mat_idx, device=self.device, dtype=torch.long)

        QV_m = qv[:, idx - 1].double().cpu().numpy()
        S1_m = S1[:, idx].double().cpu().numpy()
        return QV_m, S1_m

    @staticmethod
    def safe_bsinv(price, T_j):
        out = np.full(N_STRIKE, np.nan)
        ok = np.isfinite(price) & (price > _INTRIN + 1e-9) & (price < _UPPER - 1e-9)
        for m in np.flatnonzero(ok):
            try:
                out[m] = bsinv(price[m], 1.0, STRIKES[m], T_j, "otm")
            except Exception:
                pass
        return out

    def price_surface(self, H, nu, rho, xi_vec, n_paths=5000):
        """Prices an 8x11 implied volatility surface using the mixed estimator."""
        QV_m, S1_m = self.simulate_gpu(H, nu, rho, xi_vec, n_paths=n_paths)
        out = np.empty((N_MAT, N_STRIKE))

        for j, T_j in enumerate(MATURITIES):
            QV = QV_m[:, j][:, np.newaxis]
            S1T = S1_m[:, j][:, np.newaxis]
            Q = QV.max() + 1e-9

            X = bs(S1T, K_ROW, (1.0 - rho**2) * QV, o="otm")
            Yc = bs(S1T, K_ROW, rho**2 * (Q - QV), o="otm")
            eY = bs(1.0, K_ROW, rho**2 * Q, o="otm")

            Xc, Yd = X - X.mean(0), Yc - Yc.mean(0)
            varX, varY = (Xc**2).mean(0), (Yd**2).mean(0)
            covXY = (Xc * Yd).mean(0)
            denom = np.sqrt(np.maximum(varX * varY, 1e-300))
            corr = np.where(denom > 1e-150, covXY / denom, 0.0)
            usable = (varY > 1e-10 * np.maximum(varX, 1e-300)) & (np.abs(corr) > 0.05)
            c = np.where(usable, -covXY / np.maximum(varY, 1e-300), 0.0)

            price = (X + c[np.newaxis, :] * (Yc - eY)).mean(axis=0)
            out[j] = self.safe_bsinv(price, T_j)

        return out.ravel()


def generate_dataset(out_path, n_samples=40000, n_paths=5000, n_per_yr=800, seed=42):
    sim = RoughBergomiSimulator(n_per_yr=n_per_yr)
    sampler = qmc.LatinHypercube(d=N_INPUT, seed=seed)
    params = qmc.scale(sampler.random(n=n_samples), L_BOUNDS, U_BOUNDS)

    X_out = np.zeros((n_samples, N_INPUT), dtype=np.float32)
    y_out = np.full((n_samples, N_OUTPUT), np.nan, dtype=np.float32)

    for i in tqdm(range(n_samples), desc="Generating surfaces"):
        try:
            X_out[i] = params[i]
            y_out[i] = sim.price_surface(params[i, 0], params[i, 1], params[i, 2], params[i, 3:], n_paths)
        except Exception:
            continue

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez(
        out_path,
        X=X_out,
        y=y_out,
        strikes=STRIKES,
        maturities=MATURITIES,
        l_bounds=L_BOUNDS,
        u_bounds=U_BOUNDS,
        n_per_yr=n_per_yr,
        n_paths=n_paths,
    )
    print(f"Saved {n_samples:,} surfaces to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/rbergomi_v3.npz")
    parser.add_argument("--n-samples", type=int, default=40000)
    parser.add_argument("--n-paths", type=int, default=5000)
    parser.add_argument("--n-per-yr", type=int, default=800)
    args = parser.parse_args()
    generate_dataset(args.out, args.n_samples, args.n_paths, args.n_per_yr)
