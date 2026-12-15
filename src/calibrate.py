"""
Batched multi-start gradient calibration over the frozen neural surrogate.
"""

import numpy as np
import torch


def load_surrogate(model_path, norm_path, width=256, device=None):
    from src.surrogate import HorvathNet

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nz = np.load(norm_path)
    net = HorvathNet(width=width).to(dev)
    net.load_state_dict(torch.load(model_path, map_location=dev, weights_only=True))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, nz, dev


def calibrate_surfaces(surfaces, net, norm_stats, device, n_start=3, n_step=1500, lr=0.05):
    """
    Calibrates a batch of implied volatility surfaces (n, 88) with optional NaNs.
    Returns calibrated parameters in original units, shape (n, 11).
    """
    lo, hi = norm_stats["lo"], norm_stats["hi"]
    mu_t = torch.tensor(norm_stats["iv_mu"], dtype=torch.float32, device=device)
    sd_t = torch.tensor(norm_stats["iv_sd"], dtype=torch.float32, device=device)

    surfaces = np.atleast_2d(surfaces)
    n = len(surfaces)
    tgt_raw = torch.tensor(surfaces, dtype=torch.float32, device=device)
    mask = torch.isfinite(tgt_raw).float()
    tgt = torch.nan_to_num((tgt_raw - mu_t) / sd_t, nan=0.0)

    best_z = None
    best_loss = torch.full((n,), float("inf"), device=device)

    for s in range(n_start):
        z = (
            torch.zeros(n, 11, device=device)
            if s == 0
            else (torch.rand(n, 11, device=device) * 1.6 - 0.8)
        )
        z.requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)

        for step in range(n_step):
            opt.zero_grad()
            pred = net(torch.clamp(z, -1.0, 1.0))
            per = (((pred - tgt) ** 2) * mask).sum(1) / mask.sum(1)
            per.sum().backward()
            opt.step()
            if step == int(n_step * 0.6):
                for gp in opt.param_groups:
                    gp["lr"] = lr * 0.2

        with torch.no_grad():
            zc = torch.clamp(z, -1.0, 1.0)
            pred = net(zc)
            per = (((pred - tgt) ** 2) * mask).sum(1) / mask.sum(1)
            take = per < best_loss
            best_loss = torch.where(take, per, best_loss)
            best_z = zc.clone() if best_z is None else torch.where(take.unsqueeze(1), zc, best_z)

    zc_np = best_z.detach().cpu().numpy()
    return (zc_np + 1.0) / 2.0 * (hi - lo) + lo
