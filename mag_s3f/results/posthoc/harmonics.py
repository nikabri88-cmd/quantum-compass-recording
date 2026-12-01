#!/usr/bin/env python3
"""Post-hoc check: how the anisotropy of the compass yield splits into azimuthal orders m about the molecular z axis
(the receptor axis), for the MAG-S3e patterns and the MAG-S3c pairs with real geometry, dipolar coupling and
relaxation. In-plane jitter sigma scales the amplitude of order m by exp(-m^2 sigma^2 / 2), so the power that survives
is sum_m share_m exp(-m^2 sigma^2). Usage: python3 -I harmonics.py S3F_CODE S3C_REFS OUT_JSON"""
import glob
import importlib.util
import json
import os
import sys

import numpy as np
from scipy.special import sph_harm_y

S3F, REFS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NT, NP = 181, 256
TH = np.linspace(0, np.pi, NT)
PH = np.arange(NP) * 2 * np.pi / NP
T, P = np.meshgrid(TH, PH, indexing="ij")
GRID = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
W = np.sin(TH)                                    # area weight per theta row


def fib(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    ph = np.pi * (1 + 5 ** 0.5) * k
    return np.column_stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z])


def real_sh_basis(X, L):
    th = np.arccos(np.clip(X[:, 2], -1, 1))
    ph = np.arctan2(X[:, 1], X[:, 0])
    cols, lm = [], []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), th, ph)
            cols.append(np.sqrt(2) * (y.real if m > 0 else y.imag) if m != 0 else y.real)
            lm.append((l, m))
    return np.column_stack(cols), lm


def shares(F):
    """F on the (theta, phi) grid. Share of anisotropic power by |m| (all l), from the azimuthal Fourier transform."""
    F = F - np.sum(W[:, None] * F) / (NP * W.sum())
    c = np.fft.rfft(F, axis=1) / NP
    pw = np.abs(c) ** 2
    pw[:, 1:] *= 2
    per_m = (W[:, None] * pw).sum(0)
    per_m /= per_m.sum()
    return per_m


def l2_shares(F):
    """Share of the quadratic (l = 2) block by |m|."""
    B, lm = real_sh_basis(GRID, 2)
    w = np.repeat(W, NP)
    coef = np.linalg.lstsq(B * np.sqrt(w)[:, None], F.reshape(-1) * np.sqrt(w), rcond=None)[0]
    e = {0: 0.0, 1: 0.0, 2: 0.0}
    for (l, m), a in zip(lm, coef):
        if l == 2:
            e[abs(m)] += a * a
    tot = sum(e.values())
    return {k: v / tot for k, v in e.items()}


def survive(per_m, sd):
    s = np.deg2rad(sd)
    m = np.arange(len(per_m))
    return float(np.sum(per_m * np.exp(-(m * s) ** 2)))


def summarize(F):
    pm = shares(F)
    return dict(m0=float(pm[0]), m1=float(pm[1]), m2=float(pm[2]), m3plus=float(pm[3:].sum()),
                l2=l2_shares(F), survive={str(sd): survive(pm, sd) for sd in (10, 30, 40, 60, 360)})


res = {}
spec = importlib.util.spec_from_file_location("mag_s3e", os.path.join(S3F, "mag_s3e.py"))
M = importlib.util.module_from_spec(spec)
sys.modules["mag_s3e"] = M
spec.loader.exec_module(M)
for name in ("p9", "p9q"):
    pat = M.PATTERNS[name]
    vals = np.concatenate([pat(GRID[i:i + 2000]) for i in range(0, len(GRID), 2000)])
    res[name] = summarize(vals.reshape(NT, NP))

L = 12
for f in sorted(glob.glob(os.path.join(REFS, "ref_*.json"))):
    d = json.load(open(f))
    half = fib(int(d["grid_half"]))
    X = np.vstack([half, -half])
    Y = np.concatenate([d["yp"], d["ym"]])
    B, _ = real_sh_basis(X, L)
    coef, *_ = np.linalg.lstsq(B, Y, rcond=None)
    resid = float(np.std(Y - B @ coef) / max(np.std(Y), 1e-30))
    Bg, _ = real_sh_basis(GRID, L)
    s = summarize((Bg @ coef).reshape(NT, NP))
    s["fit_residual"] = resid
    res[os.path.basename(f)[4:-5]] = s

json.dump(res, open(OUT, "w"), indent=1)
print(f"{'pattern':26s}  m0    m1    m2    m3+  | l2: m0   m1   m2 | power left at 30/40/60/360 | fit")
for k, s in res.items():
    sv = s["survive"]
    print(f"{k:26s} {s['m0']:.2f}  {s['m1']:.2f}  {s['m2']:.2f}  {s['m3plus']:.2f} | "
          f"{s['l2'][0]:.2f} {s['l2'][1]:.2f} {s['l2'][2]:.2f} | {sv['30']:.2f} {sv['40']:.2f} {sv['60']:.2f} {sv['360']:.2f}"
          f" | {s.get('fit_residual', 0):.1e}")
