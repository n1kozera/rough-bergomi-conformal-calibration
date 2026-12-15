"""
OptionMetrics IvyDB US (WRDS) preprocessing and interpolation onto the 8x11
Rough Bergomi grid, plus empirical calibration and uncertainty evaluation.
Note: OptionMetrics data is proprietary and not redistributed in this repo.
"""

import argparse
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from src.calibrate import load_surrogate, calibrate_surfaces
from src.conformal import PNAMES, compute_jacobian_se, predict_jacobian_intervals

MATS = np.array([0.1, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.0])
STRIKES = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
LOGK = np.log(STRIKES)
N_MAT, N_STRIKE = len(MATS), len(STRIKES)


def build_daily_surface(day, fw, min_otm_rows=20, min_tenors=4):
    """Interpolates one trading day onto the 8x11 grid (NaN outside quoted range)."""
    if len(fw) < 2:
        return None

    fw = fw.sort_values("days")
    day = day.copy()
    day["fwd"] = np.interp(day["days"], fw["days"], fw["forwardprice"])
    day["m"] = day["impl_strike"] / day["fwd"]

    # Out-of-the-money options only
    otm = ((day["cp_flag"] == "P") & (day["m"] < 1.0)) | (
        (day["cp_flag"] == "C") & (day["m"] >= 1.0)
    )
    day = day[otm]
    if len(day) < min_otm_rows:
        return None

    tenors = np.sort(day["days"].unique())
    if len(tenors) < min_tenors:
        return None

    # Stage 1: cubic spline in log-moneyness (no extrapolation)
    iv_t = np.full((len(tenors), N_STRIKE), np.nan)
    for i, dd in enumerate(tenors):
        t = day[day["days"] == dd].drop_duplicates("m").sort_values("m")
        if len(t) < 4:
            continue
        lm, iv = np.log(t["m"].values), t["impl_volatility"].values
        inside = (LOGK >= lm[0]) & (LOGK <= lm[-1])
        if inside.any():
            iv_t[i, inside] = CubicSpline(lm, iv)(LOGK[inside])

    if not np.isfinite(iv_t).any():
        return None

    # Stage 2: linear interpolation in total implied variance (sigma^2 * T)
    T_q = tenors / 365.0
    out = np.full((N_MAT, N_STRIKE), np.nan)
    for k in range(N_STRIKE):
        ok = np.isfinite(iv_t[:, k])
        if ok.sum() < 2:
            continue
        Tk = T_q[ok]
        w = (iv_t[ok, k] ** 2) * Tk
        inside = (MATS >= Tk[0]) & (MATS <= Tk[-1])
        if inside.any():
            out[inside, k] = np.sqrt(np.interp(MATS[inside], Tk, w) / MATS[inside])

    return out.ravel() if np.isfinite(out).any() else None


def preprocess_optionmetrics(surf_csv, fwd_csv, out_npz, max_dispersion=0.05):
    s = pd.read_csv(surf_csv, parse_dates=["date"])
    f = pd.read_csv(fwd_csv, parse_dates=["date", "expiration"])
    s.columns = [c.lower() for c in s.columns]
    f.columns = [c.lower() for c in f.columns]

    f["days"] = (f["expiration"] - f["date"]).dt.days
    f = f[(f["days"] > 0) & (f["days"] <= 800)]

    s = s[(s["impl_strike"] > 0) & s["impl_volatility"].notna()]
    s = s[s["dispersion"] <= max_dispersion]

    s_by = dict(list(s.groupby("date")))
    f_by = dict(list(f.groupby("date")))
    common_dates = sorted(set(s_by) & set(f_by))

    rows, keep = [], []
    for d in common_dates:
        grid = build_daily_surface(s_by[d], f_by[d])
        if grid is not None:
            rows.append(grid)
            keep.append(d)

    Y_spx = np.array(rows)
    dates_spx = pd.to_datetime(keep)
    np.savez(out_npz, Y=Y_spx, dates=dates_spx.values, strikes=STRIKES, maturities=MATS)
    print(f"Built {len(Y_spx):,} SPX surfaces ({np.isfinite(Y_spx).mean()*100:.1f}% populated) -> {out_npz}")


def calibrate_spx(grid_npz, model_path, norm_path, conf_path, jac_path, out_npz):
    g = np.load(grid_npz, allow_pickle=True)
    Y_spx, dates = g["Y"], pd.to_datetime(g["dates"])

    net, norm_stats, device = load_surrogate(model_path, norm_path, width=256)
    qhat = np.load(conf_path)["qhat"]
    jac = np.load(jac_path)
    q_jac, floor = jac["q_jac"], jac["floor"]

    theta = calibrate_surfaces(Y_spx, net, norm_stats, device)
    mask = np.isfinite(Y_spx)
    se = compute_jacobian_se(theta, mask, net, norm_stats, device)
    _, _, width_jac = predict_jacobian_intervals(theta, se, q_jac, floor)

    np.savez(
        out_npz,
        theta=theta,
        se=se,
        width_jac=width_jac,
        qhat=qhat,
        dates=dates.values,
    )
    print(f"\n{'Param':<8}{'Median':>10}{'Fixed HW':>11}{'Jacobian HW':>13}{'Ratio':>8}")
    for k, nm in enumerate(PNAMES):
        wj = np.median(width_jac[:, k])
        print(f"{nm:<8}{np.median(theta[:, k]):>10.4f}{qhat[k]:>11.4f}{wj:>13.4f}{wj/qhat[k]:>7.1f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("preprocess")
    p1.add_argument("--surf", required=True)
    p1.add_argument("--fwd", required=True)
    p1.add_argument("--out", default="data/spx_grid.npz")

    p2 = sub.add_parser("calibrate")
    p2.add_argument("--grid", default="data/spx_grid.npz")
    p2.add_argument("--model", default="weights/v3_model_w256.pt")
    p2.add_argument("--norm", default="weights/v3_norm.npz")
    p2.add_argument("--conf", default="weights/v3_conformal.npz")
    p2.add_argument("--jac", default="weights/v3_jacobian.npz")
    p2.add_argument("--out", default="data/spx_calibrated.npz")

    args = parser.parse_args()
    if args.cmd == "preprocess":
        preprocess_optionmetrics(args.surf, args.fwd, args.out)
    else:
        calibrate_spx(args.grid, args.model, args.norm, args.conf, args.jac, args.out)
