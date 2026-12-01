#!/usr/bin/env python3
"""
MAG-S3e - the yield pattern p9 from the Julia run, as even real spherical harmonics.

Input: data/mag_s2b_yields_p9.csv, the singlet yield of the MAG-S2 pair with the nine protons of |a_iso| > 0.4 mT
(RadicalPy 1.0.9), computed exactly with the separable-radicals method on the 1000 Fibonacci directions of MAG-S2
(label fit) and on the 400 out-of-sample directions of MAG-S2, uniform_dirs(rng_for(31, 1), 400) (label test).

Fit: the yield on the antipodally closed grid (antipodes by the exact parity of the yield) is fitted by least squares
with the even real spherical harmonics of mag_s2.real_sh up to degree L. L is the smallest even degree from 10 up
at which the out-of-sample RMS error on the test directions is at most OOS_RMS_MAX of the SD of the yield
(MAG-S2: 0.243%).
p9q keeps the degrees 0 and 2 of that fit: the quadratic form of the same pattern.

Usage
  python3 -I make_p9.py [--check]       writes physics_p9.json; --check recomputes and compares with the stored file

The check passes when the rebuilt file is the same byte for byte or, on a CPU whose floating-point kernels differ in
the last bits, when its structure, strings and integers are the same and every number agrees to REL_TOL relative or
ABS_TOL absolute (the convention of the environment checks of MAG-S3b).
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from scipy import special  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join("data", "mag_s2b_yields_p9.csv")
OUT = "physics_p9.json"
OOS_RMS_MAX = 0.0025
L_CANDIDATES = tuple(range(10, 61, 2))
N_FIT, N_TEST = 1000, 400
REL_TOL, ABS_TOL = 1e-9, 1e-12


def file_sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def fibonacci_sphere(n):
    """mag_s2.fibonacci_sphere, repeated here so that this script needs no other file."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    ang = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([r * np.cos(ang), r * np.sin(ang), z])


def test_dirs():
    """mag_s2.uniform_dirs(rng_for(31, 1), 400)."""
    rng = np.random.default_rng(np.random.SeedSequence([31, 1]))
    n = rng.standard_normal((N_TEST, 3))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def even_terms(L):
    """Degrees and orders of the even real harmonics up to L, in the column order of mag_s2.real_sh."""
    return [(l, m) for l in range(0, L + 1, 2) for m in range(-l, l + 1)]


def angles(v):
    return np.arccos(np.clip(v[:, 2], -1.0, 1.0)), np.arctan2(v[:, 1], v[:, 0])


def even_basis(L, v):
    """Columns of mag_s2.real_sh for the even degrees: m > 0 sqrt(2) Re Y, m < 0 sqrt(2) Im Y, m = 0 Re Y, with
    Y = scipy.special.sph_harm_y (sph_harm_y_all gives the same numbers in one call)."""
    theta, phi = angles(v)
    Y = special.sph_harm_y_all(L, L, theta, phi)
    cols = []
    for l, m in even_terms(L):
        y = Y[l, abs(m)]
        cols.append(np.sqrt(2.0) * y.real if m > 0 else (np.sqrt(2.0) * y.imag if m < 0 else y.real))
    return np.column_stack(cols)


class EvenSH:
    """Pattern of even real harmonics (the evaluator mag_s3e uses): value at unit vectors n (..., 3)."""

    def __init__(self, phys):
        self.L = int(phys["L"])
        self.mean, self.sd = float(phys["mean"]), float(phys["sd"])
        self.A_re = np.zeros((self.L + 1, self.L + 1))
        self.A_im = np.zeros((self.L + 1, self.L + 1))
        for c, l, m in zip(phys["coef"], phys["degrees"], phys["orders"]):
            if m > 0:
                self.A_re[l, m] += np.sqrt(2.0) * c
            elif m < 0:
                self.A_im[l, -m] += np.sqrt(2.0) * c
            else:
                self.A_re[l, 0] += c

    def __call__(self, n):
        shape = n.shape[:-1]
        theta, phi = angles(n.reshape(-1, 3))
        Y = special.sph_harm_y_all(self.L, self.L, theta, phi)[:, :self.L + 1]
        out = np.einsum("lm,lmp->p", self.A_re, Y.real) + np.einsum("lm,lmp->p", self.A_im, Y.imag)
        return out.reshape(shape)


def read_csv(path):
    header, rows = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                header.append(line[1:].strip())
            elif line.strip() and not line.startswith("j,"):
                j, label, x, y, z, v = line.strip().split(",")
                rows.append((int(j), label, float(x), float(y), float(z), float(v)))
    rows.sort()
    return header, rows


def differences(a, b, path="", out=None):
    """Places where two physics files differ: numbers beyond REL_TOL relative and ABS_TOL absolute, everything else
    (keys, lengths, strings, integers, booleans) exactly. Returns a list of (path, a, b)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append((path, "keys", sorted(set(a) ^ set(b))))
        for k in sorted(set(a) & set(b)):
            differences(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, "length", [len(a), len(b)]))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                differences(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float):
        if not (abs(a - b) <= ABS_TOL or abs(a - b) <= REL_TOL * max(abs(a), abs(b))):
            out.append((path, a, b))
    elif type(a) is not type(b) or a != b:
        out.append((path, a, b))
    return out


def agreement(rebuilt, stored):
    """("exact" | "tolerance" | "differs", differences) for a rebuilt physics file against the stored one."""
    rebuilt = json.loads(json.dumps(rebuilt))
    if json.dumps(rebuilt, sort_keys=True) == json.dumps(stored, sort_keys=True):
        return "exact", []
    d = differences(rebuilt, stored)
    return ("tolerance" if not d else "differs"), d


def build():
    header, rows = read_csv(os.path.join(HERE, CSV))
    J = [r[0] for r in rows]
    if J != list(range(1, N_FIT + N_TEST + 1)):
        sys.exit("the csv does not hold directions 1-1400 exactly once")
    if [r[1] for r in rows] != ["fit"] * N_FIT + ["test"] * N_TEST:
        sys.exit("labels of the csv are not 1000 fit then 400 test")
    D = np.array([r[2:5] for r in rows])
    y = np.array([r[5] for r in rows])
    base, test = fibonacci_sphere(N_FIT), test_dirs()
    dir_err = dict(fit=float(np.max(np.abs(D[:N_FIT] - base))), test=float(np.max(np.abs(D[N_FIT:] - test))))
    if max(dir_err.values()) > 1e-15 or not np.all(np.isfinite(y)):
        sys.exit(f"directions of the csv differ from the MAG-S2 grids or yields are not finite: {dir_err}")
    grid = np.vstack([base, -base])
    vals = np.concatenate([y[:N_FIT], y[:N_FIT]])
    yt = y[N_FIT:]
    sd = float(vals.std())
    scan, chosen = [], None
    for L in L_CANDIDATES:
        B = even_basis(L, grid)
        coef, *_ = np.linalg.lstsq(B, vals, rcond=None)
        terms = even_terms(L)
        phys = dict(L=L, coef=coef.tolist(), degrees=[l for l, _ in terms], orders=[m for _, m in terms],
                    mean=float(vals.mean()), sd=sd)
        pat = EvenSH(phys)
        fit_rms = float(np.sqrt(np.mean((pat(grid) - vals) ** 2)))
        e = pat(test) - yt
        row = dict(L=L, n_coef=len(coef), cond=float(np.linalg.cond(B)), fit_rms_over_sd=fit_rms / sd,
                   oos_rms_over_sd=float(np.sqrt(np.mean(e ** 2))) / sd, oos_max_over_sd=float(np.max(np.abs(e))) / sd)
        scan.append(row)
        if row["oos_rms_over_sd"] <= OOS_RMS_MAX:
            chosen = (phys, row)
            break
    if chosen is None:
        sys.exit("no degree in the candidates meets the out-of-sample rule")
    phys, row = chosen
    L = phys["L"]
    coef = np.array(phys["coef"])
    degs = np.array(phys["degrees"])
    power = {str(l): float(np.sum(coef[degs == l] ** 2)) for l in range(2, L + 1, 2)}
    total = sum(power.values())
    # p9q: degrees 0 and 2 of the same fit; its own mean and SD over the closed grid
    keep = degs <= 2
    q = dict(L=2, coef=coef[keep].tolist(), degrees=degs[keep].tolist(),
             orders=np.array(phys["orders"])[keep].tolist(), mean=0.0, sd=1.0)
    qv = EvenSH(q)(grid)
    q.update(mean=float(qv.mean()), sd=float(qv.std()))
    pat = EvenSH(phys)
    rng = np.random.default_rng(np.random.SeedSequence([71, 1]))
    pts = rng.standard_normal((2000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    parity = float(max(np.max(np.abs(pat(pts) - pat(-pts))), np.max(np.abs(EvenSH(q)(pts) - EvenSH(q)(-pts)))))
    out = dict(
        what="MAG-S3e yield pattern p9: MAG-S2 pair with 9 protons, even real harmonics fitted to the exact Julia yields",
        source=dict(csv=CSV, csv_sha256=file_sha256(os.path.join(HERE, CSV)), csv_header=header,
                    direction_max_abs_diff=dir_err),
        rule=dict(oos_rms_limit_over_sd=OOS_RMS_MAX, candidates=list(L_CANDIDATES), scan=scan),
        p9=dict(phys, stats=dict(mean=float(vals.mean()), sd=sd, min=float(vals.min()), max=float(vals.max()),
                                 relative_anisotropy=float((vals.max() - vals.min()) / vals.mean()),
                                 test_mean=float(yt.mean())),
                fit=row, degree_power=power, degree2_share=power["2"] / total),
        p9q=q,
        parity_max_abs=parity,
    )
    return out


def main():
    out = build()
    path = os.path.join(HERE, OUT)
    if "--check" in sys.argv:
        with open(path) as fh:
            stored = json.load(fh)
        how, diff = agreement(out, stored)
        if how == "exact":
            print("physics_p9.json reproduced exactly")
        elif how == "tolerance":
            print(f"physics_p9.json reproduced to {REL_TOL:g} relative or {ABS_TOL:g} absolute (last bits of this CPU)")
        else:
            print(f"physics_p9.json DIFFERS from the recomputed fit in {len(diff)} places, first: {diff[:3]}")
        sys.exit(0 if how != "differs" else 1)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    r = out["p9"]["fit"]
    print(f"L = {r['L']}, {r['n_coef']} coefficients, out-of-sample RMS {100 * r['oos_rms_over_sd']:.3f}% of SD, "
          f"max {100 * r['oos_max_over_sd']:.2f}%, degree-2 share {100 * out['p9']['degree2_share']:.1f}%, "
          f"parity {out['parity_max_abs']:.1e}")


if __name__ == "__main__":
    main()
