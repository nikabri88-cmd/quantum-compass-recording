#!/usr/bin/env python3
"""Post-hoc check: azimuthal orders of the CISS cells of MAG-S3c. The yield of a cell on the full sphere is split into
its even part (the ordinary compass, Phi(n) = Phi(-n)) and its odd part (the polarity CISS adds). Each part is
decomposed into orders m about the molecular z axis (the receptor axis); the power left after in-plane jitter sigma is
sum_m share_m exp(-m^2 sigma^2). Usage: python3 -I ciss_harmonics.py CELLS_DIR OUT_JSON"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.special import sph_harm_y

CELLS, OUT = sys.argv[1], sys.argv[2]
L = 12
NT, NP = 121, 128
TH = np.linspace(0, np.pi, NT)
PH = np.arange(NP) * 2 * np.pi / NP
T, P = np.meshgrid(TH, PH, indexing="ij")
GRID = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
W = np.sin(TH)


def fib(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    ph = np.pi * (1 + 5 ** 0.5) * k
    return np.column_stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z])


def basis(X):
    th = np.arccos(np.clip(X[:, 2], -1, 1))
    ph = np.arctan2(X[:, 1], X[:, 0])
    cols = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), th, ph)
            cols.append(np.sqrt(2) * (y.real if m > 0 else y.imag) if m != 0 else y.real)
    return np.column_stack(cols)


def m_shares(F):
    F = F - np.sum(W[:, None] * F) / (NP * W.sum())
    c = np.fft.rfft(F, axis=1) / NP
    pw = np.abs(c) ** 2
    pw[:, 1:] *= 2
    per = (W[:, None] * pw).sum(0)
    tot = per.sum()
    return per / tot if tot > 0 else per, tot


def survive(per, sd):
    m = np.arange(len(per))
    return float(np.sum(per * np.exp(-(m * np.deg2rad(sd)) ** 2)))


HALF = fib(1000)
X = np.vstack([HALF, -HALF])
B = basis(X)
BG = basis(GRID)
pinv = np.linalg.pinv(B)
rows = []
for f in sorted(glob.glob(os.path.join(CELLS, "*.json"))):
    d = json.load(open(f))
    if int(d["grid_half"]) != 1000:
        continue
    c = d["cell"]
    yp, ym = np.array(d["yp"]), np.array(d["ym"])
    Y = np.concatenate([yp, ym])
    G = (BG @ (pinv @ Y)).reshape(NT, NP)
    Gm = G[::-1, :][:, (np.arange(NP) + NP // 2) % NP]          # the value at -n on the same grid
    even, odd = (G + Gm) / 2, (G - Gm) / 2
    pe, te = m_shares(even)
    po, to = m_shares(odd)
    rows.append(dict(name=os.path.basename(f)[:-5], system=c["system"], axis=c["axis"], form=c["form"],
                     relax=c["relax"], k=c["k"], chi=c["chi"], m=c["m"],
                     odd_over_even=float(np.sqrt(to / te)) if te > 0 else None,
                     even=dict(m0=float(pe[0]), m1=float(pe[1]), m2=float(pe[2]), left360=survive(pe, 360)),
                     odd=dict(m0=float(po[0]), m1=float(po[1]), m2=float(po[2]), left360=survive(po, 360),
                              left40=survive(po, 40))))

groups = defaultdict(list)
for r in rows:
    groups[(r["system"], r["axis"], r["form"])].append(r)
summary = {}
for key, rs in sorted(groups.items()):
    med = lambda f: float(np.median([f(r) for r in rs]))          # noqa: E731
    summary["/".join(key)] = dict(n=len(rs), odd_over_even=med(lambda r: r["odd_over_even"]),
                                  even_m0=med(lambda r: r["even"]["m0"]), even_left360=med(lambda r: r["even"]["left360"]),
                                  odd_m0=med(lambda r: r["odd"]["m0"]), odd_m1=med(lambda r: r["odd"]["m1"]),
                                  odd_left40=med(lambda r: r["odd"]["left40"]), odd_left360=med(lambda r: r["odd"]["left360"]))
json.dump(dict(rows=rows, summary=summary), open(OUT, "w"), indent=1)
print(f"{'system/axis/form':22s} n   odd/even | even: m0  left360 | odd: m0   m1   left40 left360")
for k, s in summary.items():
    print(f"{k:22s} {s['n']:3d}  {s['odd_over_even']:.3f}   |   {s['even_m0']:.2f}   {s['even_left360']:.2f}   |"
          f"  {s['odd_m0']:.2f} {s['odd_m1']:.2f}  {s['odd_left40']:.2f}   {s['odd_left360']:.2f}")
