#!/usr/bin/env python3
"""
MAG-S3e - the radical-pair code with a yield pattern from nine protons, and the source of the Klein labels of MAG-S3.
Protocol version 0.3.

Physics. The pair of MAG-S2 v0.1.2 (flavin anion with N5 and N10, tryptophan cation with N1, anisotropic tensors from
RadicalPy 1.0.9, 50 uT, k = 1e6 s^-1, J = D = 0) gets the nine protons of the RadicalPy database with |a_iso| > 0.4 mT
(Hbeta1, H1 and H4 of the tryptophan cation; H25, H26, H27, H24, H29 and H30 of the flavin anion): 55296 spin states.
Its singlet yield was computed exactly in Julia with the separable-radicals method, which is exact for J = D = 0, on the
1000 Fibonacci directions of MAG-S2 and on the 400 out-of-sample directions of MAG-S2 (data/mag_s2b_yields_p9.csv,
notebook notebooks/MAG-S3e_p9_julia.ipynb). make_p9.py fits even real spherical harmonics up to the smallest even
degree whose out-of-sample error is at most 0.25% of the SD of the yield (L = 36, 0.199%) and writes physics_p9.json.
Pattern p9 is that fit; pattern p9q keeps its degrees 0 and 2, the quadratic form of the same pattern.

Recording. Everything else is the frozen MAG-S3 v0.1.0 recording (bird, retina, neurons, schedule, drift, gain noise,
counts, readouts and the topology pipeline of MAG-S2). mag_s3.py is imported unchanged after a check of its SHA-256;
this module only teaches its receptor_matrix two more pattern names and records the parity of their modulation.

Cells (birds 301-500): the reference design of MAG-S3 (K = 800, R = 4, T = 2 s, delta = 1, 200 cells, simultaneous
recording, sigma_g = 0.1) with the patterns p9 (with the atlas RP2 and sphere), p9q, ren and mags2, and the same design
with R = 16 for p9 (with the atlas) and p9q.

Invariants. I1: the frozen MAG-S2 code reproduces bird 1 of MAG-S2 (MAG-S3 check, once per run). I2: the compass
modulation of p9 and p9q is the same for n and -n (every record of those cells). I3: with this module loaded, the
MAG-S3 stage-2 record of bird 101 in the reference cell is reproduced (compass, polar and shuffled populations), so the
two new names leave the frozen recording unchanged: bitwise by fingerprint, or, when another CPU changes the last bits,
by barcodes, null bars and shapes within the tolerance of I1 of MAG-S3. I4: physics_p9.json, its csv and the stored
I3 record carry the frozen SHA-256, and make_p9.py rebuilds physics_p9.json (byte for byte, or to 1e-9 relative or 1e-12 absolute
on a CPU whose kernels differ in the last bits). I5, checked by analyze_s3e.py:
every record is there, complete and finite, and its labels follow from its barcodes by the frozen MAG-S2 rule.

Modes
  physics   I4, harmonic spectra of mags2, ren, p9 and p9q, parity of the patterns (no topology)
  smoke     small end-to-end check on bird 9501 with p9 and p9q, no shape verdicts; I3
  run       the cells on birds 301-500 (resumable; --max-hours stops cleanly), invariants.json with I1, I3 and I4,
            run_complete.json once every cell is done

Exit codes: 0 done, 1 a check failed, 3 the run stopped at the time limit (rerun the same command to go on).

Usage
  python3 -I mag_s3e.py physics --out OUT
  python3 -I mag_s3e.py smoke --out OUT [--no-topology]
  python3 -I mag_s3e.py run --out OUT [--workers 2] [--max-hours 3] [--seeds 301-500] [--cells ref_p9,ref_p9q]
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"                              # before NumPy loads BLAS

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, replace  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from numpy.polynomial.legendre import leggauss, legval  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_VERSION = "0.3"

# Frozen files of MAG-S3 v0.1.0 (DOI 10.5281/zenodo.24043500), which carry MAG-S2 v0.1.2 (DOI 10.5281/zenodo.24030614)
FROZEN = {
    "mag_s3.py": "1df703af63a2af71a94385d33276ad39a422e9abaa040fdf4bcb618344e1f350",
    "mag_s2.py": "2352aefe0fe5974732c318b365f4fb5477ffc47fb78b12748bca2515465829c4",
    "physics.json": "647bc0ccb1312991a1b772193cac39f4ced1481c591422c50659bb822a3100c5",
    "mag_s2_bird1.json": "0b603a65362e999a0c1da09ee0d6edc0e2864dcd690a2f277978d541943b2d86",
}
# Inputs of this study (I4)
INPUTS = {
    "physics_p9.json": "a2cf7d8a20188c0b69f3d8d51a52b045469c18c8a7b1212c3aa18ddf92143293",
    "data/mag_s2b_yields_p9.csv": "55b99b62bbf388d6ab6d30ac664a6618c392b573571f3b8dbe8c2298337c3b93",
    "mag_s3_stage2_bird101.json": "f28ede2b442f6d7d90f5923fee588d41816eb942485a326910ffa50cc0ba3686",
}
OWN_FILES = ("mag_s3e.py", "make_p9.py", "analyze_s3e.py", "test_s3e.py", "scripts/pipeline.sh")


def file_sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def frozen_mismatches():
    out = []
    for name, digest in {**FROZEN, **INPUTS}.items():
        path = os.path.join(HERE, name)
        if not os.path.exists(path) or file_sha256(path) != digest:
            out.append(name)
    return out


def load_module(name, filename):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bad = frozen_mismatches()
if bad:
    sys.exit("frozen files or inputs differ from the declared SHA-256: " + ", ".join(bad))
m3 = load_module("mag_s3", "mag_s3.py")
mp9 = load_module("make_p9", "make_p9.py")
m2, P2, rng_for = m3.m2, m3.P2, m3.rng_for
CODE_HASHES = dict(mag_s3e=file_sha256(os.path.abspath(__file__)), make_p9=file_sha256(os.path.join(HERE, "make_p9.py")),
                   physics_p9=INPUTS["physics_p9.json"], csv=INPUTS["data/mag_s2b_yields_p9.csv"],
                   i3_record=INPUTS["mag_s3_stage2_bird101.json"],
                   mag_s3=FROZEN["mag_s3.py"], mag_s2=FROZEN["mag_s2.py"], physics=FROZEN["physics.json"])

with open(os.path.join(HERE, "physics_p9.json")) as _fh:
    PHYS_P9 = json.load(_fh)
PATTERNS = {"p9": mp9.EvenSH(PHYS_P9["p9"]), "p9q": mp9.EvenSH(PHYS_P9["p9q"])}
PATTERN_CHUNK = 10      # directions per call: 400 receptors x 10 directions, about 0.2 GB for the harmonics of L = 36


# --------------------------------------------------------------------------------------------------------------
# Two more pattern names for the frozen recording
# --------------------------------------------------------------------------------------------------------------
_S3_RECEPTOR_MATRIX = m3.receptor_matrix
_S3_MODULATION = m3.modulation
LAST_PARITY = {}


def receptor_matrix(bird, kind, dirs, eps=0.0):
    """Receptor signals (receptors x directions). p9 and p9q go through mag_s2.receptor_signals like mags2 does in
    MAG-S3; every other name goes to the frozen function unchanged."""
    if kind in PATTERNS:
        pat = PATTERNS[kind]
        out = np.empty((len(bird.R), len(dirs)))
        for a in range(0, len(dirs), PATTERN_CHUNK):
            out[:, a:a + PATTERN_CHUNK] = m2.receptor_signals("rp", dirs[a:a + PATTERN_CHUNK], bird.R, pat)
        return out
    return _S3_RECEPTOR_MATRIX(bird, kind, dirs, eps)


def modulation(bird, d, cond):
    """The frozen modulation; for p9 and p9q it also keeps the parity of the compass modulation (I2) for the record."""
    u = _S3_MODULATION(bird, d, cond)
    if cond == "compass" and d.pattern in PATTERNS:
        K2 = d.K // 2
        LAST_PARITY[(bird.seed, m3.design_key(d))] = dict(max_diff=float(np.max(np.abs(u[:, :K2] - u[:, K2:]))),
                                                          max_abs=float(np.max(np.abs(u))))
    return u


m3.receptor_matrix = receptor_matrix
m3.modulation = modulation

# --------------------------------------------------------------------------------------------------------------
# Cells and birds
# --------------------------------------------------------------------------------------------------------------
REF = m3.REFERENCE      # K = 800, R = 4, T = 2 s, delta = 1, 200 cells, sim, sigma_g = 0.1, atlas RP2 and sphere
CELLS = {
    "ref_p9": replace(REF, pattern="p9"),
    "ref_p9q": replace(REF, pattern="p9q", atlas=()),
    "ref_ren": replace(REF, pattern="ren", atlas=()),
    "ref_mags2": replace(REF, pattern="mags2", atlas=()),
    "r16_p9": replace(REF, pattern="p9", R=16),
    "r16_p9q": replace(REF, pattern="p9q", R=16, atlas=()),
}
SEEDS = tuple(range(301, 501))   # 200 birds, the author's choice of 26 November 2026
SMOKE_SEED = 9501

# I3: MAG-S3 v0.1.0 stage 2, cell "ref" (the reference design without atlas), bird 101, as stored in
# results/confirmatory_run_v04/confirmatory_v04.tar.gz (s2/ref/seed_101.json); mag_s3_stage2_bird101.json keeps its
# fingerprints and topology (scripts/make_i3_reference.py)
I3_SEED = 101
I3_DESIGN = replace(REF, atlas=())
I3_FILE = "mag_s3_stage2_bird101.json"
I3_FINGERPRINTS = dict(compass="0019045f530299b227f540f38c7f1abcaf6bc9d617e6c541e19b767d8f37779f",
                       polar="9b61de1883751a24f42c67fddada4a363afa0565ee9b36fef4b57fd3ccfbc626",
                       shuffled="785356561cb555d056891e41575050b6b823e0696fe270b7afcac8541ef8162a")
I2_TOL = 1e-12


def i3_populations():
    """The compass, polar and shuffled populations of the I3 record, rebuilt with this module loaded, and the random
    streams that MAG-S3 gave their topology."""
    d, seed = I3_DESIGN, I3_SEED
    bird = m3.Bird(seed)
    key = m3.design_key(d)
    sched = m3.schedule(bird, d)
    pops, streams = {}, {}
    for cond in ("compass", "polar"):
        u = m3.modulation(bird, d, cond)
        C, keep, ana, _ = m3.record_condition(bird, d, u, sched, m3.COND_CODE[cond], key)
        pops[cond] = C[keep][:, :, ana].mean(2).T
        streams[cond] = (seed, 31, key, m3.COND_CODE[cond])
    X = pops["compass"]
    prng = rng_for(seed, 32, key)
    pops["shuffled"] = np.column_stack([X[prng.permutation(X.shape[0]), j] for j in range(X.shape[1])])
    streams["shuffled"] = (seed, 35, key)
    return pops, streams


def topology_diff(recs, stored):
    """Largest differences of the barcodes and null bars of recomputed topology records from stored ones (both:
    condition -> record), and the shapes of both; a barcode of another length counts as an infinite difference."""
    bars, null = 0.0, 0.0
    for c, ref in stored.items():
        rec = recs[c]
        for z in ("Z2", "Z3"):
            for h in ("H1", "H2"):
                a, b = rec["bars"][z][h], ref["bars"][z][h]
                bars = max(bars, float("inf") if len(a) != len(b) else max([abs(x - y) for x, y in zip(a, b)] or [0.0]))
                null = max(null, abs(rec["null"][z][h] - ref["null"][z][h]))
    return dict(bars_max_abs_diff=float(bars), null_max_abs_diff=float(null),
                shapes={c: recs[c]["shape"] for c in stored}, shapes_stored={c: stored[c]["shape"] for c in stored})


def i3_check(topology=None):
    """I3. The rebuilt populations are compared bitwise with the stored fingerprints. When a fingerprint differs
    (floating-point kernels of another CPU change the last bits), their barcodes, null bars and shapes are recomputed
    with the streams of the record and compared with the stored ones within the tolerance of I1 of MAG-S3
    (m3.I1_TOL); this needs ripser. topology: None recomputes them only after a fingerprint differs, True always."""
    pops, streams = i3_populations()
    got = {c: m3.fingerprint(X) for c, X in pops.items()}
    fp_ok = bool(all(got[c] == v for c, v in I3_FINGERPRINTS.items()))
    out = dict(fingerprints=got, fingerprint_ok=fp_ok, bars_max_abs_diff=None, null_max_abs_diff=None, shapes=None,
               shapes_stored=None)
    if topology or (topology is None and not fp_ok):
        with open(os.path.join(HERE, I3_FILE)) as fh:
            stored = {c: v["topology"] for c, v in json.load(fh)["conditions"].items()}
        try:
            recs = {c: m3.topology_record(pops[c], rng_for(*streams[c])) for c in pops}
        except ImportError as exc:                   # ripser missing: the tolerance check cannot run here
            out["topology_error"] = str(exc)
        else:
            out.update(topology_diff(recs, stored))
    tol_ok = bool(out["bars_max_abs_diff"] is not None and out["bars_max_abs_diff"] <= m3.I1_TOL
                  and out["null_max_abs_diff"] <= m3.I1_TOL and out["shapes"] == out["shapes_stored"])
    out["ok"] = bool(fp_ok or tol_ok)
    return out


# --------------------------------------------------------------------------------------------------------------
# Physics mode: I4, spectra and parity
# --------------------------------------------------------------------------------------------------------------
def ren_power(lmax=36, nodes=400):
    """Power of the Ren et al. pattern of MAG-S3 per degree (zonal, Gauss-Legendre in cos theta)."""
    mu, w = leggauss(nodes)
    c = np.deg2rad(m3.REN_C_DEG)
    f = -np.exp(-np.arcsin(mu) ** 2 / (2 * c * c))
    out = {}
    for l in range(1, lmax + 1):
        a = 2 * np.pi * np.sqrt((2 * l + 1) / (4 * np.pi)) * np.sum(w * f * legval(mu, [0] * l + [1]))
        out[l] = float(a * a)
    return out


def shares(power):
    tot = sum(v for l, v in power.items() if int(l) >= 1)
    return {str(l): float(v / tot) for l, v in sorted(power.items(), key=lambda t: int(t[0])) if int(l) >= 1}


def physics_mode():
    with open(os.path.join(HERE, "physics.json")) as fh:
        phys2 = json.load(fh)
    how, diff = mp9.agreement(mp9.build(), PHYS_P9)
    rng = rng_for(71, 2)
    pts = rng.standard_normal((4000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    parity = {k: float(np.max(np.abs(p(pts) - p(-pts)))) for k, p in PATTERNS.items()}
    p9_power = {l: v for l, v in PHYS_P9["p9"]["degree_power"].items()}
    spectra = dict(mags2=shares({int(l): v for l, v in phys2["degree_power"].items()}), ren=shares(ren_power()),
                   p9=shares({int(l): v for l, v in p9_power.items()}), p9q={"2": 1.0})
    beyond2 = {k: float(1.0 - s.get("2", 0.0)) for k, s in spectra.items()}
    return dict(I4=dict(hashes_ok=not frozen_mismatches(), rebuilt=how, rebuilt_ok=how != "differs",
                        n_differences=len(diff), first_differences=diff[:5],
                        oos_rms_over_sd=PHYS_P9["p9"]["fit"]["oos_rms_over_sd"], L=PHYS_P9["p9"]["L"]),
                parity_max_abs=parity, share_beyond_degree2=beyond2, spectra=spectra)


# --------------------------------------------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------------------------------------------
def smoke(topology=True):
    issues = []
    s = SMOKE_SEED
    bird = m3.Bird(s)
    for name in PATTERNS:
        d = replace(REF, pattern=name, n_tuned=30, K=20, R=4, atlas=("rp2",), topology=topology)
        u = m3.modulation(bird, d, "compass")
        if not np.all(np.abs(u) <= 0.5 + 1e-12):
            issues.append(f"{name}: modulation outside [-1/2, 1/2]")
        if np.max(np.abs(u[:, :10] - u[:, 10:])) > I2_TOL:
            issues.append(f"{name}: compass modulation differs between n and -n")
        if not np.all(np.isfinite(u)) or np.ptp(u, axis=1).min() <= 0:
            issues.append(f"{name}: modulation not finite or flat")
        r = m3.simulate(d, s)
        for cond, rec in r["conditions"].items():
            if cond != "shuffled" and not (rec["counts_ok"] and rec["rates_ok"] and rec["finite"]):
                issues.append(f"bad record {name} {cond}")
    i3 = i3_check()
    if not i3["ok"]:
        issues.append(f"I3 failed {i3}")
    # the frozen names still go to the frozen function
    d = replace(REF, n_tuned=30, K=20)
    a = receptor_matrix(bird, "ren", bird.dirs(20))
    b = _S3_RECEPTOR_MATRIX(bird, "ren", bird.dirs(20))
    if not np.array_equal(a, b):
        issues.append("ren receptor matrix changed by the wrapper")
    return issues


# --------------------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------------------
def _job(args):
    name, seed, out = args
    path = os.path.join(out, name, f"seed_{seed}.json")
    if os.path.exists(path):
        return name, seed, 0.0
    t0 = time.time()
    d = CELLS[name]
    r = m3.simulate(d, seed)
    r["cell"] = name
    r["design"] = asdict(d)
    r["code"] = CODE_HASHES
    if d.pattern in PATTERNS:
        r["I2"] = LAST_PARITY.pop((int(seed), m3.design_key(d)))
    r["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    m3.write_json_atomic(path, r)
    return name, seed, time.time() - t0


def run_jobs(cells, seeds, out, workers, max_hours):
    """Missing (cell, seed) jobs, the longest cells first. At the time limit no new job starts, queued jobs are
    cancelled and the running ones finish; a worker that dies stops the run with an error."""
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    order = sorted(cells, key=lambda c: CELLS[c].pattern != "p9")
    jobs = [(name, s, out) for name in order for s in seeds
            if not os.path.exists(os.path.join(out, name, f"seed_{s}.json"))]
    t0 = time.time()
    done, nxt = 0, 0
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        pending = set()
        try:
            while nxt < len(jobs) or pending:
                late = bool(max_hours and time.time() - t0 > max_hours * 3600)
                if late:
                    pending = {f for f in pending if not f.cancel()}
                while not late and nxt < len(jobs) and len(pending) < 2 * workers:
                    pending.add(ex.submit(_job, jobs[nxt]))
                    nxt += 1
                if not pending:
                    break
                finished, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for f in finished:
                    if f.cancelled():
                        continue
                    f.result()
                    done += 1
                    if done % 25 == 0 or done == len(jobs):
                        print(f"{done}/{len(jobs)} jobs, {time.time() - t0:.0f} s", flush=True)
        except BrokenProcessPool:
            sys.exit("a worker process died (out of memory?); rerun the same command, with fewer --workers if it repeats")
    if done < len(jobs):
        print("stopped at the time limit; rerun the same command to continue", flush=True)
        return False
    return True


def i1_ok(i1):
    """I1 as MAG-S3 judges it (analyze.py of MAG-S3 v0.1.0): the frozen files carry their hashes, and the population of
    bird 1 of MAG-S2 matches bitwise or its barcode, null bars and shape match within m3.I1_TOL. Returns (ok, how)."""
    if not isinstance(i1, dict):
        return False, None
    if not (i1.get("mag_s2_sha256") == FROZEN["mag_s2.py"] and i1.get("physics_sha256") == FROZEN["physics.json"]
            and i1.get("bird1_file_sha256") == FROZEN["mag_s2_bird1.json"]):
        return False, None
    if i1.get("fingerprint_ok") is True:
        return True, "bitwise"
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)   # noqa: E731
    near = bool(num(i1.get("bars_max_abs_diff")) and i1["bars_max_abs_diff"] <= m3.I1_TOL
                and num(i1.get("null_max_abs_diff")) and i1["null_max_abs_diff"] <= m3.I1_TOL
                and i1.get("shape") is not None and i1.get("shape") == i1.get("shape_stored"))
    return near, ("tolerance" if near else None)


def write_invariants(out):
    """invariants.json of a run folder: I1 and I3 once per code version (I2 sits in the records, I4 in physics mode)."""
    path = os.path.join(out, "invariants.json")
    inv = {}
    if os.path.exists(path):
        with open(path) as fh:
            inv = json.load(fh)
    if inv.get("code") != CODE_HASHES:
        inv = dict(code=CODE_HASHES)
    if "I1" not in inv:
        inv["I1"] = m3.mag_s2_bird1_check()
    if "I3" not in inv:
        inv["I3"] = i3_check()
    if "I4" not in inv:
        how, diff = mp9.agreement(mp9.build(), PHYS_P9)
        inv["I4"] = dict(hashes_ok=not frozen_mismatches(), rebuilt=how, rebuilt_ok=how != "differs",
                         n_differences=len(diff), first_differences=diff[:5])
    m3.write_json_atomic(path, inv, indent=1)
    return inv


def parse_seeds(text):
    return m3.parse_seeds(text)


def metadata(mode):
    meta = m3.metadata(mode)
    meta.update(study="MAG-S3e", protocol=PROTOCOL_VERSION, code=CODE_HASHES,
                own_files={f: file_sha256(os.path.join(HERE, f)) for f in OWN_FILES if os.path.exists(os.path.join(HERE, f))},
                scipy=scipy.__version__, cells={k: asdict(v) for k, v in CELLS.items()})
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["physics", "smoke", "run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--cells", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--no-topology", action="store_true", help="smoke only: skip ripser (local checks)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = metadata(a.mode)
    t0 = time.time()
    if a.mode == "physics":
        res = physics_mode()
        m3.write_json_atomic(os.path.join(a.out, "physics_s3e.json"), res, indent=1)
        print(json.dumps(dict(I4=res["I4"], parity_max_abs=res["parity_max_abs"],
                              share_beyond_degree2=res["share_beyond_degree2"]), indent=1))
        meta["ok"] = bool(res["I4"]["hashes_ok"] and res["I4"]["rebuilt_ok"]
                          and max(res["parity_max_abs"].values()) <= 1e-14)
        rc = 0 if meta["ok"] else 1
    elif a.mode == "smoke":
        issues = smoke(topology=not a.no_topology)
        meta["issues"] = issues
        print(json.dumps(dict(issues=issues), indent=1))
        rc = 1 if issues else 0
    else:
        seeds = parse_seeds(a.seeds) if a.seeds else list(SEEDS)
        cells = a.cells.split(",") if a.cells else list(CELLS)
        unknown = [c for c in cells if c not in CELLS]
        if unknown:
            sys.exit("unknown cells: " + ", ".join(unknown))
        meta.update(seeds=seeds, run_cells=cells)
        inv = write_invariants(a.out)
        meta["invariants_ok"] = bool(i1_ok(inv["I1"])[0] and inv["I3"]["ok"] and inv["I4"]["hashes_ok"]
                                     and inv["I4"]["rebuilt_ok"])
        meta["complete"] = run_jobs(cells, seeds, a.out, a.workers, a.max_hours)
        rc = 0 if meta["complete"] else 3
    meta["seconds"] = round(time.time() - t0, 1)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    m3.write_json_atomic(os.path.join(a.out, f"meta_{a.mode}_{stamp}.json"), meta, indent=1)
    if a.mode == "run" and meta["complete"] and sorted(cells) == sorted(CELLS):
        m3.write_json_atomic(os.path.join(a.out, "run_complete.json"), dict(seeds=seeds, code=CODE_HASHES,
                                                                             meta=f"meta_run_{stamp}.json"), indent=1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
