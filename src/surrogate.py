"""
Neural network pricing surrogate (Horvath et al., 2021) with ELU activations
for smooth gradient-based calibration and masked MSE loss for NaN wing cells.
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class HorvathNet(nn.Module):
    def __init__(self, d_in=11, d_out=88, width=256, depth=4):
        super().__init__()
        layers = [nn.Linear(d_in, width), nn.ELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.ELU()]
        layers += [nn.Linear(width, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def masked_mse(pred, target, mask):
    return (((pred - target) ** 2) * mask).sum() / mask.sum()


def norm_x(x, lo, hi):
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def denorm_x(z, lo, hi):
    return (z + 1.0) / 2.0 * (hi - lo) + lo


def train_surrogate(data_path, weights_dir="weights", width=256, epochs=200, patience=25, lr=1e-3):
    os.makedirs(weights_dir, exist_ok=True)
    d = np.load(data_path)
    X_raw, y_raw = d["X"].astype(np.float64), d["y"].astype(np.float64)
    lo, hi = d["l_bounds"], d["u_bounds"]

    keep = np.isfinite(y_raw).any(1) & np.isfinite(X_raw).all(1)
    X_raw, y_raw = X_raw[keep], y_raw[keep]

    n = len(X_raw)
    idx = np.random.RandomState(42).permutation(n)
    n_tr, n_cal = int(0.80 * n), int(0.10 * n)
    tr, cal, te = idx[:n_tr], idx[n_tr : n_tr + n_cal], idx[n_tr + n_cal :]

    # Fit per-cell normalisation strictly on the training split
    iv_mu = np.nanmean(y_raw[tr], axis=0)
    iv_sd = np.nanstd(y_raw[tr], axis=0)
    iv_sd = np.where(iv_sd < 1e-8, 1.0, iv_sd)

    def make_tensors(sel):
        xs = torch.tensor(norm_x(X_raw[sel], lo, hi), dtype=torch.float32)
        yv = (y_raw[sel] - iv_mu) / iv_sd
        ms = torch.tensor(np.isfinite(yv), dtype=torch.float32)
        ys = torch.tensor(np.nan_to_num(yv, nan=0.0), dtype=torch.float32)
        return xs, ys, ms

    Xtr, Ytr, Mtr = make_tensors(tr)
    Xca, Yca, Mca = make_tensors(cal)
    Xte, _, _ = make_tensors(te)

    train_loader = DataLoader(TensorDataset(Xtr, Ytr, Mtr), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xca, Yca, Mca), batch_size=512, shuffle=False)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HorvathNet(width=width).to(dev)
    opt = optim.Adam(model.parameters(), lr=lr)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)

    best, wait = np.inf, 0
    model_path = os.path.join(weights_dir, f"v3_model_w{width}.pt")

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb, mb in train_loader:
            xb, yb, mb = xb.to(dev), yb.to(dev), mb.to(dev)
            opt.zero_grad()
            loss = masked_mse(model(xb), yb, mb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        trl = tot / len(Xtr)

        model.eval()
        tot = 0.0
        with torch.no_grad():
            for xb, yb, mb in val_loader:
                xb, yb, mb = xb.to(dev), yb.to(dev), mb.to(dev)
                tot += masked_mse(model(xb), yb, mb).item() * len(xb)
        vl = tot / len(Xca)
        sch.step(vl)

        if vl < best:
            best, wait = vl, 0
            torch.save(model.state_dict(), model_path)
        else:
            wait += 1

        if ep % 20 == 0 or ep == 1:
            print(f"Epoch {ep:3d} | train {trl:.6f} | val {vl:.6f}")
        if wait >= patience:
            print(f"Early stopping at epoch {ep}")
            break

    model.load_state_dict(torch.load(model_path, map_location=dev, weights_only=True))
    model.eval()
    with torch.no_grad():
        pred = model(Xte.to(dev)).cpu().numpy() * iv_sd + iv_mu

    tn = y_raw[te]
    m = np.isfinite(tn)
    rmse = np.sqrt(np.mean((pred[m] - tn[m]) ** 2))
    mare = np.mean(np.abs(pred[m] - tn[m]) / np.abs(tn[m])) * 100
    print(f"Width {width} test vs noisy labels: RMSE={rmse:.6f}, MARE={mare:.4f}%")

    np.savez(
        os.path.join(weights_dir, "v3_norm.npz"),
        lo=lo, hi=hi, iv_mu=iv_mu, iv_sd=iv_sd, tr=tr, cal=cal, te=te, keep=keep,
    )
    print(f"Saved model to {model_path} and normalisation stats to {weights_dir}/v3_norm.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/rbergomi_v3.npz")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--width", type=int, default=256)
    args = parser.parse_args()
    train_surrogate(args.data, args.weights_dir, args.width)
