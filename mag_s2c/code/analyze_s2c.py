#!/usr/bin/env python3
"""
MAG-S2c frozen analysis. Reads the CSV files written by mag_s2c.jl and the inputs, and writes results.json.

For every job: forward yield per direction (mean over samples), range, shares of the anisotropy by order m about the
receptor axis z on the ring grid, the amplitude left after in-plane jitter of 40, 60 and 360 degrees. For sampled
jobs the power of each order is corrected for the noise of the samples: |mean c_m|^2 - Var(c_m) / M (floored at 0),
with c_m the Fourier coefficients of each sample's map; the noise and a jackknife over samples are reported.

Hypotheses (protocol v0.2), all on the rung P11 with the dipole:
  H1  C-cry4a: amplitude left at 360 degrees <= 0.56
  H2  D-cry4a: amplitude left at 360 degrees <= 0.20
  H3  for each of C-cry4a, C-own, D-cry4a: |m0(P9) - m0(P11)| <= 0.05 and |left360(P9) - left360(P11)| <= 0.05
Invariant I6 (grid): P0 with the dipole, m-shares on the main grid equal those on the check grid within 0.01.

Usage: python3 -I analyze_s2c.py INPUTS_JSON OUT_DIR RESULTS_JSON
"""
import glob
import json
import os
import sys

import numpy as np

SDS = (40, 60, 360)


def read_csv(path):
    rows = {}
    for line in open(path):
        if line.startswith(("#", "dir")):
            continue
        f = line.strip().split(",")
        if len(f) < 4:
            continue
        rows[(int(f[0]), int(f[1]))] = float(f[2])
    return rows


def coeffs(values, grid):
    """Power per order m per ring (weighted), before summing: returns complex c[ring, m] and weights."""
    v = np.asarray(values, float).reshape(len(grid["cos_theta"]), grid["n_phi"])
    w = np.asarray(grid["weights"])
    mean = float(np.sum(w[:, None] * v) / (np.sum(w) * grid["n_phi"]))
    c = np.fft.rfft(v - mean, axis=1) / grid["n_phi"]
    mult = np.full(c.shape[1], 2.0)
    mult[0] = 1.0
    if grid["n_phi"] % 2 == 0:
        mult[-1] = 1.0
    return c, w, mult


def shares_from(values_by_sample, grid):
    """values_by_sample: array (M, n_dirs). Returns noise-corrected shares, raw shares of the mean map, noise share."""
    V = np.asarray(values_by_sample, float)
    cs = []
    for row in V:
        c, w, mult = coeffs(row, grid)
        cs.append(c)
    cs = np.array(cs)                                    # (M, rings, m)
    cbar = cs.mean(axis=0)
    raw = (w[:, None] * mult[None, :] * np.abs(cbar) ** 2).sum(axis=0)
    if len(V) > 1:
        var = (np.abs(cs - cbar) ** 2).sum(axis=0) / (len(V) - 1) / len(V)
        noise = (w[:, None] * mult[None, :] * var).sum(axis=0)
    else:
        noise = np.zeros_like(raw)
    corr = np.clip(raw - noise, 0.0, None)
    return corr / corr.sum(), raw / raw.sum(), float(noise.sum() / raw.sum())


def left(shares, sd):
    s = np.deg2rad(sd)
    m = np.arange(len(shares))
    return float(np.sqrt(np.sum(shares * np.exp(-(m * s) ** 2))))


def summarize(V, grid):
    sh, raw, noise = shares_from(V, grid)
    mean_map = V.mean(axis=0)
    out = dict(M=int(len(V)), mean_forward=float(np.average(mean_map, weights=np.repeat(grid["weights"], grid["n_phi"]))),
               range=float(mean_map.max() - mean_map.min()), noise_power_share=noise,
               shares=sh[:6].tolist(), m0=float(sh[0]), shares_raw=raw[:6].tolist(),
               left={str(sd): left(sh, sd) for sd in SDS})
    if len(V) >= 3:                                      # jackknife over samples
        jk = []
        for k in range(len(V)):
            s_k, _, _ = shares_from(np.delete(V, k, axis=0), grid)
            jk.append([s_k[0], left(s_k, 360)])
        jk = np.array(jk)
        n = len(V)
        se = np.sqrt((n - 1) / n * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
        out["jackknife_se"] = dict(m0=float(se[0]), left360=float(se[1]))
    return out


def main(inp_path, out_dir, res_path):
    inp = json.load(open(inp_path))
    res = dict(jobs={}, hypotheses={}, invariants={})
    for path in sorted(glob.glob(os.path.join(out_dir, "*.csv"))):
        name = os.path.basename(path)[:-4]
        gname = name.split("_")[-1]
        grid = inp["grids"][gname]
        rows = read_csv(path)
        nd = len(grid["dirs"])
        ms = sorted({m for _, m in rows})
        V = np.array([[rows.get((i + 1, m), np.nan) for i in range(nd)] for m in ms])
        if np.isnan(V).any():
            res["jobs"][name] = dict(complete=False, rows=len(rows))
            continue
        res["jobs"][name] = dict(complete=True, **summarize(V, grid))
    J = res["jobs"]

    def get(rung, cell, d="D", var="main", g="main"):
        return J.get(f"{rung}_{cell}_{d}_{var}_{g}", {})
    # I6
    i6 = {}
    for cell in ("C-cry4a", "C-own", "D-cry4a"):
        a, b = get("P0", cell), get("P0", cell, g="check")
        if a.get("complete") and b.get("complete"):
            i6[cell] = float(np.max(np.abs(np.array(a["shares"]) - np.array(b["shares"]))))
    res["invariants"]["I6"] = dict(max_share_diff=i6, passed=bool(i6) and max(i6.values()) <= 0.01)
    # hypotheses
    c, d = get("P11", "C-cry4a"), get("P11", "D-cry4a")
    if c.get("complete"):
        res["hypotheses"]["H1"] = dict(value=c["left"]["360"], limit=0.56, met=c["left"]["360"] <= 0.56)
    if d.get("complete"):
        res["hypotheses"]["H2"] = dict(value=d["left"]["360"], limit=0.20, met=d["left"]["360"] <= 0.20)
    h3 = {}
    for cell in ("C-cry4a", "C-own", "D-cry4a"):
        a, b = get("P9", cell), get("P11", cell)
        if a.get("complete") and b.get("complete"):
            dm0, dl = abs(a["m0"] - b["m0"]), abs(a["left"]["360"] - b["left"]["360"])
            h3[cell] = dict(d_m0=dm0, d_left360=dl, met=dm0 <= 0.05 and dl <= 0.05)
    if len(h3) == 3:
        res["hypotheses"]["H3"] = dict(cells=h3, met=all(v["met"] for v in h3.values()))
    json.dump(res, open(res_path, "w"), indent=1)
    for k, v in sorted(J.items()):
        if v.get("complete"):
            print(f"{k:38s} M={v['M']} range={v['range']:.2e} m0={v['m0']:.3f} left40/60/360="
                  f"{v['left']['40']:.3f}/{v['left']['60']:.3f}/{v['left']['360']:.3f} noise={v['noise_power_share']:.3f}")
        else:
            print(f"{k:38s} incomplete ({v['rows']} rows)")
    print(json.dumps(dict(hypotheses=res["hypotheses"], invariants=res["invariants"]), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
