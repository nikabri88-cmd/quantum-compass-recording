#!/usr/bin/env python3
"""
MAG-S3f - tests of the bird with a given jitter, of the decoder and the code dimension, of the cells and of the frozen
analysis. No test needs ripser: the analysis tests run on synthetic records whose labels the frozen MAG-S2 rule
derives from their barcodes.

Usage
  python3 -I test_s3f.py
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import copy  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, filename):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


F = load("mag_s3f", "mag_s3f.py")
A = load("analyze_s3f", "analyze_s3f.py")
M3E, m2, m3 = F.M3E, F.m2, F.m3
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


# --------------------------------------------------------------------------------------------------------------
# Bird, cells, decoder, code dimension
# --------------------------------------------------------------------------------------------------------------
@test
def bird_at_10_degrees_is_the_frozen_bird():
    for s in (501, 9511):
        a, b = m3.Bird(s), F.JitterBird(s, 10)
        for k in ("v", "R", "eyes", "W", "sign", "r0_tuned", "first", "eta_tuned"):
            assert np.array_equal(getattr(a, k), getattr(b, k)), k
        assert b.retina_same


@test
def jitter_turns_only_the_molecules_in_the_receptor_plane():
    s = 502
    frozen = m3.Bird(s)
    xi = None
    for sd in F.LEVELS:
        b = F.JitterBird(s, sd)
        assert b.retina_same and np.array_equal(b.v, frozen.v) and np.array_equal(b.W, frozen.W)
        assert np.max(np.abs(b.R[:, :, 2] - frozen.v)) < 1e-15                    # z axis along the receptor
        assert np.max(np.abs(np.einsum("ijk,ijl->ikl", b.R, b.R) - np.eye(3))) < 1e-12
        up = np.array([0.0, 0.0, 1.0])
        x0 = up - (frozen.v @ up)[:, None] * frozen.v
        x0 /= np.linalg.norm(x0, axis=1, keepdims=True)
        y0 = np.cross(frozen.v, x0)
        phi = np.arctan2(np.einsum("ij,ij->i", b.R[:, :, 0], y0), np.einsum("ij,ij->i", b.R[:, :, 0], x0))
        if xi is None:                                                           # sd = 10: |phi| < 60 degrees
            xi = phi / np.deg2rad(sd)
        d = np.angle(np.exp(1j * (phi - np.deg2rad(sd) * xi)))                   # the same draws, scaled, mod 2 pi
        assert np.max(np.abs(d)) < 1e-9, sd


@test
def uniform_at_360_degrees():
    s = np.deg2rad(360.0)
    assert 1 - np.exp(-s * s / 2) > 1 - 3e-9
    b = F.JitterBird(503, 360)
    frozen = m3.Bird(503)
    c = np.einsum("ij,ij->i", b.R[:, :, 0], frozen.R[:, :, 0])
    assert abs(np.mean(c)) < 0.15 and np.std(c) > 0.6        # 400 angles spread over the circle


@test
def i6_and_i7_pass():
    i6, i7 = F.i6_check(), F.i7_check()
    assert i6["ok"], i6
    assert i7["ok"], i7
    assert i7["axial_code"]["median_error_deg"] <= 1.0 and 55.0 <= i7["no_direction"]["median_error_deg"] <= 65.0


@test
def decoder_finds_a_clean_code_and_is_axial():
    rng = np.random.default_rng(5)
    h = m2.uniform_dirs(rng, 60)
    dirs = np.vstack([h, -h])
    L = rng.standard_normal((50, 120))
    L[:, 60:] = L[:, :60]                                     # the code does not tell n from -n
    Y = np.repeat(L[:, :, None], 4, axis=2) + 1e-3 * rng.standard_normal((50, 120, 4))
    r = F.decode(Y, dirs)
    assert r["median_error_deg"] == 0.0 and r["share_over_30"] == 0.0 and r["n"] == 480


@test
def decoder_error_of_a_known_confusion():
    """Repeat 0 of direction k answers like direction j: the error of that response is the axial angle of k and j."""
    dirs = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [np.cos(0.3), np.sin(0.3), 0]])
    T = np.eye(4) * 10.0
    Y = np.repeat(T[:, :, None], 3, axis=2)
    Y[:, 0, 0] = T[:, 3]
    r = F.decode(Y, dirs)
    assert abs(r["mean_error_deg"] - np.degrees(0.3) / 12) < 1e-9 and r["share_over_30"] == 0.0


@test
def tail45_is_the_preview_measure():
    rng = np.random.default_rng(7)
    u = rng.standard_normal((40, 300))
    z = (u - u.mean(1, keepdims=True)) / (u.std(1, keepdims=True) + 1e-15)
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    v = s ** 2 / np.sum(s ** 2)
    assert F.tail45(u) == float(v[3] + v[4])
    d = replace(m3.REFERENCE, atlas=())
    t = F.tail45(m3.atlas_modulation(m3.Bird(9601), d, "rp2"))
    assert 0.25 < t < 0.45, t                                 # atlas RP2: five equal components, about 0.34
    t = F.tail45(m3.atlas_modulation(m3.Bird(9601), d, "sphere"))
    assert t < 0.02, t                                        # atlas sphere: three components


@test
def cells_are_the_declared_ones():
    assert len(F.CELLS) == 25 and F.LEVELS == (10, 20, 30, 40, 50, 60, 360)
    assert F.SEEDS == tuple(range(501, 701)) and F.SMOKE_SEED == 9511
    for p in ("p9", "p9q", "mags2"):
        keys = {m3.design_key(F.CELLS[f"{p}_s{sd}"][0]) for sd in F.LEVELS}
        assert len(keys) == 1, p                              # common noise across the levels of a pattern
        d = F.CELLS[f"{p}_s10"][0]
        assert d == replace(m3.REFERENCE, pattern=p, atlas=()) and d.delta == 1.0
    assert F.CELLS["gate"] == (m3.REFERENCE, 10) and m3.REFERENCE.atlas == ("rp2", "sphere")
    for sd in F.DEPTH_LEVELS:
        d, s = F.CELLS[f"p9_s{sd}_depth"]
        assert s == sd and d == replace(F.CELLS["p9_s10"][0], delta=round(float(F.DEPTH["delta"][str(sd)]), 4))
        assert 0.0 < d.delta < 1.0
    assert F.conditions_of(10) == ("compass", "polar") and F.conditions_of(40) == ("compass",)


@test
def polar_control_does_not_depend_on_the_jitter():
    d = replace(F.CELLS["p9_s10"][0], n_tuned=30, K=20)
    u10 = m3.modulation(F.JitterBird(9511, 10), d, "polar")
    u360 = m3.modulation(F.JitterBird(9511, 360), d, "polar")
    assert np.array_equal(u10, u360)


@test
def depth_constant_of_a_trial_bird_is_reproduced():
    D = load("make_delta", "make_delta.py")
    s = D.TRIAL_SEEDS[0]
    r = float(np.median(D.ranges(s, 40) / D.ranges(s, D.REF_SD)))
    stored = F.DEPTH["per_bird"][str(s)]["40"]
    assert abs(r - stored) <= 1e-9 * abs(stored) + 1e-12, (r, stored)
    assert F.DEPTH["trial_seeds"] == list(range(9601, 9621)) and sorted(F.DEPTH["delta"]) == ["360", "40", "60"]
    for sd in ("40", "60", "360"):
        v = sorted(F.DEPTH["per_bird"][str(x)][sd] for x in D.TRIAL_SEEDS)
        assert F.DEPTH["delta"][sd] == float(np.median(v))


@test
def frozen_files_are_checked():
    assert not F.frozen_mismatches()
    assert F.CODE_HASHES["mag_s3e"] == F.FROZEN["mag_s3e.py"] and F.CODE_HASHES["depth_p9"] == \
        F.file_sha256(os.path.join(HERE, "depth_p9.json"))
    if F.INPUTS["depth_p9.json"] is not None:
        assert F.INPUTS["depth_p9.json"] == F.CODE_HASHES["depth_p9"]


# --------------------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------------------
@test
def mcnemar_exact_values():
    a = [True] * 10 + [False] * 190
    b = [False] * 200
    r = A.mcnemar(a, b)
    assert (r["n10"], r["n01"]) == (10, 0) and abs(r["p"] - 2 ** -10) < 1e-15
    r = A.mcnemar(a, b, two_sided=True)
    assert abs(r["p"] - 2 ** -9) < 1e-15
    assert A.mcnemar(b, b)["p"] == 1.0
    r = A.mcnemar([True, None, False], [False, True, False])
    assert r["n_pairs"] == 2 and r["n10"] == 1


@test
def wilcoxon_matches_scipy_and_handles_ties():
    rng = np.random.default_rng(3)
    x = rng.normal(5, 1, 200)
    y = x - rng.normal(0.2, 1, 200)
    r = A.wilcoxon_two_sided(list(x), list(y))
    ref = stats.wilcoxon(x - y, alternative="two-sided")
    assert abs(r["p"] - ref.pvalue) < 1e-12 and r["n_pairs"] == 200
    r = A.wilcoxon_two_sided([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert r["p"] == 1.0 and r["n_nonzero"] == 0
    r = A.wilcoxon_two_sided([1.0, None, 3.0, 4.0], [0.0, 2.0, 3.0, 2.0])
    assert r["n_pairs"] == 3 and r["n_nonzero"] == 2 and r["n_a_higher"] == 2


@test
def auc_matches_brute_force():
    rng = np.random.default_rng(11)
    s = np.round(rng.normal(size=60), 1)
    y = rng.random(60) < 0.4
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert abs(A.auc(s, y) - brute) < 1e-12
    assert A.auc([1, 2], [True, True]) is None


@test
def auc_bootstrap_is_reproducible_and_drops_one_class_replicates():
    per = [[(0.3, True), (0.1, False)], [(0.25, True), (0.05, False)]] + [[(0.1, False)]] * 30
    a, b = A.auc_bootstrap(per, n_boot=300), A.auc_bootstrap(per, n_boot=300)
    assert a == b and a["auc"] == 1.0 and a["n_dropped"] > 0 and a["n_records"] == 34 and a["n_positive"] == 2


@test
def cochran_armitage_matches_enumeration():
    k, n = [1, 2, 4], [4, 4, 5]
    K = sum(k)
    scores = [1, 2, 3]
    t_obs = sum(s * x for s, x in zip(scores, k))
    num, tot_ge, tot_le = 0, 0, 0
    from math import comb
    for js in itertools.product(*[range(m + 1) for m in n]):
        if sum(js) != K:
            continue
        w = np.prod([comb(m, j) for m, j in zip(n, js)])
        t = sum(s * j for s, j in zip(scores, js))
        num += w
        tot_ge += w * (t >= t_obs)
        tot_le += w * (t <= t_obs)
    r = A.cochran_armitage_exact(k, n)
    assert abs(r["p_increase"] - tot_ge / num) < 1e-12 and abs(r["p_decrease"] - tot_le / num) < 1e-12
    assert A.cochran_armitage_exact([0, 0, 0], n)["p_increase"] == 1.0


@test
def cochran_armitage_on_200_birds_is_close_to_the_normal_test():
    k = [2, 10, 30, 70, 120, 150, 165]
    n = [200] * 7
    t0 = time.time()
    r = A.cochran_armitage_exact(k, n)
    sec = time.time() - t0
    x = np.arange(1, 8)
    p = sum(k) / sum(n)
    t = sum(xi * ki for xi, ki in zip(x, k)) - p * sum(xi * ni for xi, ni in zip(x, n))
    v = p * (1 - p) * (sum(ni * xi * xi for xi, ni in zip(x, n)) - sum(ni * xi for xi, ni in zip(x, n)) ** 2 / sum(n))
    assert r["p_increase"] < 1e-100 and t / np.sqrt(v) > 20
    r = A.cochran_armitage_exact([100, 98, 103, 99, 101, 100, 99], n)
    assert 0.2 < r["p_increase"] < 0.8 and 0.4 < r["p_two_sided"] <= 1.0
    print(f"      exact trend test of 7 x 200 birds in {sec:.1f} s")


# --------------------------------------------------------------------------------------------------------------
# Frozen analysis on synthetic runs
# --------------------------------------------------------------------------------------------------------------
NULL = {"Z2": {"H1": 1.0, "H2": 0.5}, "Z3": {"H1": 1.0, "H2": 0.5}}
N = len(F.SEEDS)


def fake_topo(shape, r2=0.5):
    if shape in ("rp2", "klein"):
        bars = {"Z2": {"H1": [10.0, 4.0 * r2, 1.0], "H2": [8.0, 0.5]}, "Z3": {"H1": [1.0], "H2": [0.3]}}
    elif shape == "sphere":
        bars = {"Z2": {"H1": [1.0], "H2": [10.0, 0.5]}, "Z3": {"H1": [1.0], "H2": [10.0, 0.5]}}
    elif shape == "point":
        bars = {"Z2": {"H1": [1.0], "H2": [0.4]}, "Z3": {"H1": [1.0], "H2": [0.4]}}
    elif shape == "other":
        bars = {"Z2": {"H1": [10.0, 6.0, 5.0], "H2": [8.0]}, "Z3": {"H1": [1.0], "H2": [0.3]}}
    else:
        raise ValueError(shape)
    raw = dict(n_points=800, bars=bars, null=copy.deepcopy(NULL))
    rec = {**raw, **m2.decide(raw, *A.FROZEN_FACTORS), "n_cells": 200}
    assert rec["shape"] == shape, (shape, r2, rec["shape"])
    return rec


def scenario(rp2_p9=None, err=None, tails=None):
    """Compass shapes, median errors and code dimensions of every cell (lists over the 200 birds). Default: MAG-S2 RP2
    everywhere, p9 and p9q RP2 nowhere, error 10 degrees, dimension 0.1."""
    sh, er, tl = {}, {}, {}
    for name in F.CELLS:
        pat = F.CELLS[name][0].pattern
        sh[name] = ["rp2" if pat in ("mags2", "ren") else "other"] * N
        er[name] = [10.0] * N
        tl[name] = [0.1] * N
    for k, v in (rp2_p9 or {}).items():
        sh[k] = v
    for k, v in (err or {}).items():
        er[k] = v
    for k, v in (tails or {}).items():
        tl[k] = v
    return sh, er, tl


def fake_run(folder, shapes, errors, tails, atlas_rp2=None, atlas_sphere=None, seeds=F.SEEDS, drop=None, bad_code=None,
             relabel=None, bad_parity=None, meta_complete=True, other_axes=None, bad_decoder=None):
    atlas_rp2 = atlas_rp2 or ["rp2"] * N
    atlas_sphere = atlas_sphere or ["sphere"] * N
    for name, (d, sd) in F.CELLS.items():
        os.makedirs(os.path.join(folder, name), exist_ok=True)
        for i, s in enumerate(seeds):
            if drop == (name, s):
                continue
            shape = shapes[name][i]
            conds = dict(compass=dict(counts_ok=True, rates_ok=True, finite=True, topology=fake_topo(shape, 0.6)),
                         shuffled=dict(finite=True, fingerprint="0" * 64, topology=fake_topo("point")))
            if sd == 10:
                conds["polar"] = dict(counts_ok=True, rates_ok=True, finite=True, topology=fake_topo("sphere"))
            for a in d.atlas:
                lab = (atlas_rp2 if a == "rp2" else atlas_sphere)[i]
                conds[a] = dict(counts_ok=True, rates_ok=True, finite=True, topology=fake_topo(lab, 0.3))
            if relabel == (name, s):
                conds["compass"]["topology"]["shape"] = "sphere"
            r = dict(seed=s, cell=name, sd=sd, design=F.asdict(d), conditions=conds,
                     retina_same=other_axes != (name, s),
                     decoder=dict(median_error_deg=errors[name][i], share_over_30=0.01, mean_error_deg=errors[name][i],
                                  n=d.K * d.R, population_matches_record=bad_decoder != (name, s)),
                     code_dims=dict(tail45=tails[name][i]),
                     code=dict(F.CODE_HASHES, mag_s3f="x") if bad_code == (name, s) else F.CODE_HASHES)
            if d.pattern in F.PATTERNS:
                r["I2"] = dict(max_diff=1e-9 if bad_parity == (name, s) else 1e-15, max_abs=0.5)
            with open(os.path.join(folder, name, f"seed_{s}.json"), "w") as fh:
                json.dump(r, fh)
    i1 = dict(mag_s2_sha256=F.FROZEN["mag_s2.py"], physics_sha256=F.FROZEN["physics.json"],
              bird1_file_sha256=F.FROZEN["mag_s2_bird1.json"], fingerprint_ok=True)
    with open(os.path.join(folder, "invariants.json"), "w") as fh:
        json.dump(dict(code=F.CODE_HASHES, I1=i1, I3=dict(ok=True, fingerprint_ok=True),
                       I4=dict(hashes_ok=True, rebuilt="exact", rebuilt_ok=True), I6=dict(ok=True),
                       I7=dict(ok=True, axial_code=dict(median_error_deg=0.0), no_direction=dict(median_error_deg=60.0))),
                  fh)
    with open(os.path.join(folder, "meta_run_20261201T000000Z.json"), "w") as fh:
        json.dump(dict(complete=meta_complete, seeds=list(seeds), code=F.CODE_HASHES, run_cells=list(F.CELLS)), fh)


def with_run(*args, **kw):
    tmp = tempfile.mkdtemp()
    try:
        fake_run(tmp, *args, **kw)
        return A.evaluate(tmp, list(F.SEEDS))
    finally:
        shutil.rmtree(tmp)


def first(k, a, b):
    return [a] * k + [b] * (N - k)


def order_hides_shape():
    """RP2 of p9 rises with the jitter and follows the code dimension; the error is lower with disorder."""
    counts = dict(s10=0, s20=5, s30=40, s40=100, s50=150, s60=170, s360=180)
    rp2 = {f"p9_{k}": first(v, "rp2", "other") for k, v in counts.items()}
    tails = {f"p9_{k}": [0.3 if x == "rp2" else 0.1 for x in rp2[f"p9_{k}"]] for k in counts}
    err = {"p9_s10": [12.0] * N, "p9_s360": [8.0] * N}
    return scenario(rp2, err, tails)


@test
def analysis_clean_run_is_valid_and_reads_a_positive_result():
    res = with_run(*order_hides_shape())
    assert res["valid"] and not res["input_issues"], res["input_issues"]
    assert all(v["verdict"] == "ok" for v in res["invariants"].values()), res["invariants"]
    assert res["invariants"]["I2"]["n_records"] == (14 + 3) * N and res["confirmatory"]
    assert res["gate"]["open"] and res["gate"]["need"] == 160
    q = res["expectations"]
    assert q["Q1"]["verdict"] == q["Q2"]["verdict"] == q["Q3"]["verdict"] == "met"
    h = res["hypotheses"]
    assert h["H1"]["verdict"] == "met" and h["H1"]["p9_s360_rp2"] == 180
    assert (h["H1"]["mcnemar_360_over_10"]["n10"], h["H1"]["mcnemar_360_over_10"]["n01"]) == (180, 0)
    assert h["H2"]["verdict"] == "met" and h["H2"]["auc"] == 1.0 and h["H2"]["n_records"] == 7 * N
    assert h["H3"]["verdict"] == "met" and h["H3"]["direction"] == "error higher with order (10 degrees)"
    s = res["supporting"]
    assert s["S3"]["smallest_level_deg"] == 60 and s["S2"]["p_increase"] < 1e-50
    assert s["S4"]["p9_s10"]["median_error"]["median"] == 12.0
    assert "H1 met" in A.report(res)


@test
def analysis_no_return_of_rp2():
    res = with_run(*scenario())
    h = res["hypotheses"]
    assert res["valid"] and h["H1"]["verdict"] == "not met" and h["H1"]["mcnemar_360_over_10"]["p"] == 1.0
    assert h["H2"]["verdict"] == "untestable" and "one label" in h["H2"]["reason"]
    assert h["H3"]["verdict"] == "not met" and h["H3"]["p"] == 1.0 and h["H3"]["direction"] is None
    assert res["supporting"]["S3"]["smallest_level_deg"] is None


@test
def analysis_h1_threshold_and_test():
    sh, er, tl = scenario({"p9_s360": first(159, "rp2", "other")})
    assert with_run(sh, er, tl)["hypotheses"]["H1"]["verdict"] == "not met"
    sh["p9_s360"] = first(160, "rp2", "other")
    assert with_run(sh, er, tl)["hypotheses"]["H1"]["verdict"] == "met"
    sh["p9_s10"] = first(160, "rp2", "other")                 # as often at 10 as at 360: the paired test fails
    res = with_run(sh, er, tl)
    assert res["hypotheses"]["H1"]["verdict"] == "not met" and res["expectations"]["Q3"]["verdict"] == "not met"


@test
def analysis_h2_needs_a_lower_bound_above_one_half():
    sh, er, tl = scenario({f"p9_s{sd}": first(20, "rp2", "other") for sd in F.LEVELS})
    rng = np.random.default_rng(1)
    for sd in F.LEVELS:
        tl[f"p9_s{sd}"] = list(rng.random(N))                    # dimension unrelated to the label
    h2 = with_run(sh, er, tl)["hypotheses"]["H2"]
    assert h2["verdict"] == "not met" and 0.35 < h2["auc"] < 0.65 and h2["ci95"][0] < 0.5


@test
def analysis_h3_is_two_sided():
    sh, er, tl = scenario(err={"p9_s10": [8.0] * N, "p9_s360": [12.0] * N})
    h3 = with_run(sh, er, tl)["hypotheses"]["H3"]
    assert h3["verdict"] == "met" and h3["direction"] == "error higher with disorder (360 degrees)"


@test
def analysis_closed_gate():
    res = with_run(*order_hides_shape(), atlas_rp2=first(159, "rp2", "point"))
    h = res["hypotheses"]
    assert res["valid"] and not res["gate"]["open"]
    assert h["H1"]["verdict"] == h["H2"]["verdict"] == "untestable" and h["H1"]["reason"] == "atlas gate closed"
    assert h["H3"]["verdict"] == "met"                         # H3 does not rest on the gate
    res = with_run(*order_hides_shape(), atlas_sphere=first(159, "sphere", "point"))
    assert not res["gate"]["open"]


@test
def analysis_q1_and_q2_close_nothing():
    sh, er, tl = order_hides_shape()
    sh["mags2_s360"] = first(159, "rp2", "other")
    res = with_run(sh, er, tl)
    assert res["expectations"]["Q2"]["verdict"] == "not met" and res["hypotheses"]["H1"]["verdict"] == "met"
    tmp = tempfile.mkdtemp()
    try:
        fake_run(tmp, *order_hides_shape())
        for s in F.SEEDS[:3]:
            path = os.path.join(tmp, "p9q_s40", f"seed_{s}.json")
            r = json.load(open(path))
            r["conditions"]["shuffled"]["topology"] = fake_topo("rp2")
            json.dump(r, open(path, "w"))
        res = A.evaluate(tmp, list(F.SEEDS))
        q = res["expectations"]["Q1"]
        assert q["verdict"] == "not met" and q["per_cell"]["p9q_s40"]["shuffled_rp2"] == 3
        assert q["per_cell"]["p9q_s40"]["limit"] == 2 and "polar_rp2" not in q["per_cell"]["p9q_s40"]
        assert res["valid"] and res["hypotheses"]["H1"]["verdict"] == "met"
    finally:
        shutil.rmtree(tmp)


@test
def analysis_depth_cells_and_e3():
    sh, er, tl = order_hides_shape()
    sh["p9_s360_depth"] = first(90, "rp2", "other")
    er["p9_s360_depth"] = [20.0] * N
    er["p9_s360"] = [8.0] * N
    e = with_run(sh, er, tl)["exploratory"]
    x = e["E5"]["s360"]
    assert x["depth"]["rp2"] == 90 and x["main"]["rp2"] == 180 and x["rp2_main_vs_depth"]["n10"] == 90
    assert x["median_error_depth"]["median"] == 20.0 and x["error_depth_vs_main"]["n_a_higher"] == N
    assert e["E3"]["delta"] == F.DEPTH["delta"]


@test
def analysis_marks_a_broken_run_invalid():
    base = order_hides_shape()
    cases = [dict(drop=("p9q_s30", 650)), dict(bad_code=("mags2_s50", 501)), dict(relabel=("p9_s20", 520)),
             dict(bad_parity=("p9_s60_depth", 699)), dict(meta_complete=False), dict(other_axes=("p9_s40", 600)),
             dict(bad_decoder=("p9q_s360", 700))]
    expect = ["missing record p9q_s30 seed 650", "record mags2_s50/501 was written by other code", None, None,
              "the newest meta_run file reports an incomplete run", None, None]
    for kw, msg in zip(cases, expect):
        res = with_run(*base, **kw)
        assert not res["valid"], kw
        assert all(v["verdict"] == "untestable" and v["reason"] == "run invalid" for v in res["hypotheses"].values())
        if msg:
            assert any(msg in x for x in res["input_issues"]), (kw, res["input_issues"])
    assert with_run(*base, other_axes=("p9_s40", 600))["invariants"]["I6"]["verdict"] == "error"
    assert with_run(*base, bad_decoder=("p9q_s360", 700))["invariants"]["I5"]["verdict"] == "error"
    res = with_run(*base, relabel=("p9_s20", 520))
    assert res["invariants"]["I5"]["relabelled"] == ["p9_s20/seed_520/compass"]


@test
def analysis_main_writes_results():
    tmp = tempfile.mkdtemp()
    try:
        fake_run(tmp, *order_hides_shape())
        argv = sys.argv
        sys.argv = ["analyze_s3f.py", tmp]
        try:
            A.main()
        finally:
            sys.argv = argv
        res = json.load(open(os.path.join(tmp, "results.json")))
        need = ("valid", "invariants", "gate", "expectations", "hypotheses", "supporting", "exploratory",
                "multiplicity", "analysis_sha256", "code")
        assert all(k in res for k in need) and res["valid"]
    finally:
        shutil.rmtree(tmp)


def main():
    failed = 0
    t0 = time.time()
    only = sys.argv[1:]
    for fn in TESTS:
        if only and fn.__name__ not in only:
            continue
        t = time.time()
        try:
            fn()
            print(f"ok    {fn.__name__} ({time.time() - t:.1f} s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}", flush=True)
            traceback.print_exc()
    n = len(only) if only else len(TESTS)
    print(f"{n - failed} of {n} tests passed in {time.time() - t0:.0f} s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
