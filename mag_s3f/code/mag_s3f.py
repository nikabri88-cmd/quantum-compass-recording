#!/usr/bin/env python3
"""
MAG-S3f - order of the molecules in the retina, shape of the code and precision of the compass.   Protocol 0.3 (draft).

One thing changes against MAG-S3e: the in-plane jitter sigma of the molecular x axis around the receptor axis. The
retina of MAG-S2 draws phi_i = sigma * xi_i with xi_i standard normal; a bird of this module draws the same xi_i and
scales them, so its receptor axes, eyes, receptive fields, neuron weights and signs, base rates and directions are the
ones of the frozen bird, and only the in-plane turn of its molecules differs. sigma = 360 degrees is uniform on the
circle to 3e-9 in circular variance.

Everything else is frozen: the patterns p9 and p9q and the wrapper of MAG-S3e v0.3 (posted SHA-256,
https://t.me/attractordm/80), the recording of MAG-S3 v0.1.0 and the physics of MAG-S2 v0.1.2. The jitter is not a
field of the frozen Design, so all jitter levels of one pattern share the design key and the noise streams of their
cell: the levels are compared with common random numbers, and two records of one bird differ only in the retina.

Cells (birds 501-700): the patterns p9, p9q and mags2 at sigma = 10, 20, 30, 40, 50, 60 and 360 degrees (the polar
control only at 10 degrees, where it is the one of every level); the gate cell, the reference design of MAG-S3 with the
Ren pattern and the atlas RP2 and sphere; three exploratory cells of p9 at 40, 60 and 360 degrees whose depth delta is
reduced by the loss of neuron signal in depth_p9.json (make_delta.py).

Measures of a compass record: the shape label of the frozen topology; the precision of a nearest-template decoder on
held-out repeats (axial error, median and share above 30 degrees) on the very population whose fingerprint the record
carries; the share of variance in principal components 4 and 5 of the noiseless code.

Invariants. I1, I3 and I4 as in MAG-S3e, I2 in every record of p9 and p9q. I6: at 10 degrees the retina of a bird is
the frozen one bit for bit, and at every level its receptor axes and eyes are the frozen ones. I7: the decoder on
synthetic codes with known answers. I5 is checked by analyze_s3f.py.

Modes
  physics   I4, I6, I7 (no topology)
  smoke     small end-to-end check on bird 9511 at 10 and 360 degrees, no shape verdicts; I3
  run       the cells on birds 501-700 (resumable; --max-hours stops cleanly), invariants.json, run_complete.json

Exit codes: 0 done, 1 a check failed, 3 the run stopped at the time limit (rerun the same command to go on).

Usage
  python3 -I mag_s3f.py physics --out OUT
  python3 -I mag_s3f.py smoke --out OUT [--no-topology]
  python3 -I mag_s3f.py run --out OUT [--workers 2] [--max-hours 0.5] [--seeds 501-700] [--cells p9_s10,p9_s360]
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, replace  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_VERSION = "0.3"

# Frozen files of MAG-S3e v0.3 as posted in https://t.me/attractordm/80, with the files of MAG-S3 v0.1.0 they carry
FROZEN = {
    "mag_s3e.py": "dbd978f9dc83356ad5fdae33c1a5ddf13d3b28b22d98f22d8adc6f1a01b8c35a",
    "make_p9.py": "718c7fe39712ac577b03d2a8e5f0a82e348f5a6bdd6b59c5ec7f321bc92d80d3",
    "physics_p9.json": "a2cf7d8a20188c0b69f3d8d51a52b045469c18c8a7b1212c3aa18ddf92143293",
    "data/mag_s2b_yields_p9.csv": "55b99b62bbf388d6ab6d30ac664a6618c392b573571f3b8dbe8c2298337c3b93",
    "mag_s3_stage2_bird101.json": "f28ede2b442f6d7d90f5923fee588d41816eb942485a326910ffa50cc0ba3686",
    "mag_s3.py": "1df703af63a2af71a94385d33276ad39a422e9abaa040fdf4bcb618344e1f350",
    "mag_s2.py": "2352aefe0fe5974732c318b365f4fb5477ffc47fb78b12748bca2515465829c4",
    "physics.json": "647bc0ccb1312991a1b772193cac39f4ced1481c591422c50659bb822a3100c5",
    "mag_s2_bird1.json": "0b603a65362e999a0c1da09ee0d6edc0e2864dcd690a2f277978d541943b2d86",
}
# Input of this study (I4): the depth constants of make_delta.py
INPUTS = {
    "depth_p9.json": "d27c777cd06a7745cb55c360aa3d6fc5b7897fc02cde118303f5301e285cd987",
}
OWN_FILES = ("mag_s3f.py", "make_delta.py", "analyze_s3f.py", "test_s3f.py", "scripts/pipeline.sh")


def file_sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def frozen_mismatches():
    out = []
    for name, digest in {**FROZEN, **INPUTS}.items():
        path = os.path.join(HERE, name)
        if not os.path.exists(path) or (digest is not None and file_sha256(path) != digest):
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


_bad = frozen_mismatches()
if _bad:
    sys.exit("frozen files or inputs differ from the declared SHA-256: " + ", ".join(_bad))
M3E = load_module("mag_s3e", "mag_s3e.py")          # loads MAG-S3 and MAG-S2 and teaches them p9 and p9q
m3, m2, rng_for = M3E.m3, M3E.m2, M3E.rng_for
PATTERNS = M3E.PATTERNS

with open(os.path.join(HERE, "depth_p9.json")) as _fh:
    DEPTH = json.load(_fh)
CODE_HASHES = dict(mag_s3f=file_sha256(os.path.abspath(__file__)), depth_p9=file_sha256(os.path.join(HERE, "depth_p9.json")),
                   **{k: v for k, v in M3E.CODE_HASHES.items()})

# --------------------------------------------------------------------------------------------------------------
# Bird with a given jitter, and the capture of the recorded compass population
# --------------------------------------------------------------------------------------------------------------
class JitterBird(m3.Bird):
    """The frozen bird with the in-plane jitter of its molecules set to sd degrees (same draws, scaled)."""

    def __init__(self, seed, sd):
        super().__init__(seed)
        v, R, eyes = m2.retina(replace(m3.P2, jitter_deg=float(sd)), rng_for(seed, 1))
        self.retina_same = bool(np.array_equal(v, self.v) and np.array_equal(eyes, self.eyes))
        self.R = R
        self.sd = sd


_FROZEN_MODULATION = m3.modulation              # the wrapper of MAG-S3e around the frozen modulation
_FROZEN_RECORD = m3.record_condition
CAPTURE = {}


def modulation(bird, d, cond):
    u = _FROZEN_MODULATION(bird, d, cond)
    if cond == "compass":
        CAPTURE["u"] = u
    return u


def record_condition(bird, d, u, sched, code, key):
    out = _FROZEN_RECORD(bird, d, u, sched, code, key)
    if code == m3.COND_CODE["compass"]:
        CAPTURE["C"] = out[:3]
    return out


m3.modulation = modulation                      # simulate looks both up as module globals
m3.record_condition = record_condition

# --------------------------------------------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------------------------------------------
DECODER_OVER = 30.0


def _unit_cols(A):
    A = A - A.mean(0, keepdims=True)
    n = np.linalg.norm(A, axis=0, keepdims=True)
    return A / np.where(n > 0, n, 1.0)


def decode(Y, dirs):
    """Nearest-template decoder on held-out repeats. Y: cells x K x repeats (counts), dirs: K x 3. For each repeat r
    the templates are the means over the other repeats; cells are standardised by the template statistics; the
    response of each direction is matched by correlation over cells against all K templates. Axial error in degrees."""
    Y = np.asarray(Y, dtype=float)
    n_rep = Y.shape[2]
    errs = []
    for r in range(n_rep):
        T = Y[:, :, [i for i in range(n_rep) if i != r]].mean(2)
        mu = T.mean(1, keepdims=True)
        sd = T.std(1, keepdims=True)
        sd = np.where(sd > 0, sd, 1.0)
        Tz = _unit_cols((T - mu) / sd)
        Xz = _unit_cols((Y[:, :, r] - mu) / sd)
        j = np.argmax(Xz.T @ Tz, axis=1)
        c = np.clip(np.abs(np.einsum("ij,ij->i", dirs, dirs[j])), 0.0, 1.0)
        errs.append(np.degrees(np.arccos(c)))
    e = np.concatenate(errs)
    return dict(median_error_deg=float(np.median(e)), share_over_30=float(np.mean(e > DECODER_OVER)),
                mean_error_deg=float(np.mean(e)), n=int(e.size))


def tail45(u):
    """Share of variance in principal components 4 and 5 of the noiseless code u (tuned cells x K): each cell is
    standardised over the directions and the mean over cells is removed at each direction, as in the exploratory
    analysis of MAG-S3e (explore_code_dimensions.py) and the preview of protocol 0.2."""
    u = np.asarray(u, dtype=float)
    z = (u - u.mean(1, keepdims=True)) / (u.std(1, keepdims=True) + 1e-15)
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    w = s ** 2 / np.sum(s ** 2)
    return float(w[3] + w[4])


# --------------------------------------------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------------------------------------------
REF = m3.REFERENCE
LEVELS = (10, 20, 30, 40, 50, 60, 360)
DEPTH_LEVELS = (40, 60, 360)
BASE = {p: replace(REF, pattern=p, atlas=()) for p in ("p9", "p9q", "mags2")}
CELLS = {}
for _p in ("p9", "p9q", "mags2"):
    for _sd in LEVELS:
        CELLS[f"{_p}_s{_sd}"] = (BASE[_p], _sd)
CELLS["gate"] = (REF, 10)                      # reference design of MAG-S3: Ren pattern, atlas RP2 and sphere
for _sd in DEPTH_LEVELS:
    CELLS[f"p9_s{_sd}_depth"] = (replace(BASE["p9"], delta=round(float(DEPTH["delta"][str(_sd)]), 4)), _sd)
SEEDS = tuple(range(501, 701))
SMOKE_SEED = 9511
I6_SEEDS = (9601, 9602, 9603)


def conditions_of(sd):
    """The polar control does not depend on the jitter (it uses the receptor axes only) and shares the noise streams
    of its cell, so it is recorded once, at 10 degrees."""
    return ("compass", "polar") if sd == 10 else ("compass",)


# --------------------------------------------------------------------------------------------------------------
# Invariants I6 and I7
# --------------------------------------------------------------------------------------------------------------
def i6_check():
    out = dict(seeds=list(I6_SEEDS), same_at_10=True, axes_same=True, molecules_turn=True)
    for s in I6_SEEDS:
        frozen = m3.Bird(s)
        for sd in LEVELS:
            b = JitterBird(s, sd)
            if sd == 10 and not np.array_equal(b.R, frozen.R):
                out["same_at_10"] = False
            if not (b.retina_same and np.array_equal(b.W, frozen.W) and np.array_equal(b.sign, frozen.sign)):
                out["axes_same"] = False
            if sd != 10 and np.array_equal(b.R, frozen.R):
                out["molecules_turn"] = False
    out["ok"] = bool(out["same_at_10"] and out["axes_same"] and out["molecules_turn"])
    return out


def i7_check():
    """Decoder on synthetic codes: an axial code of 200 cells (log rates are random quadratic forms of the 800
    directions, 20 Hz at the centre, Poisson counts, 4 repeats) must be read to a median axial error of at most 5
    degrees; counts that carry no direction must give a
    median near 60 degrees, the median axial error of a random guess."""
    rng = rng_for(9700, 1)
    h = m2.uniform_dirs(rng_for(9700, 2), 400)
    dirs = np.vstack([h, -h])
    F = np.column_stack([dirs[:, 0] * dirs[:, 1], dirs[:, 1] * dirs[:, 2], dirs[:, 0] * dirs[:, 2],
                         (dirs[:, 0] ** 2 - dirs[:, 1] ** 2) / 2, (3 * dirs[:, 2] ** 2 - 1) / (2 * np.sqrt(3))])
    A = rng.standard_normal((200, 5))
    lam = 20.0 * np.exp(3.0 * (A @ F.T) / np.sqrt(5))
    Y = rng.poisson(np.repeat(lam[:, :, None], 4, axis=2))
    good = decode(Y, dirs)
    flat = decode(rng.poisson(20.0, size=(200, 800, 4)), dirs)
    return dict(axial_code=good, no_direction=flat,
                ok=bool(good["median_error_deg"] <= 5.0 and 50.0 <= flat["median_error_deg"] <= 70.0))


# --------------------------------------------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------------------------------------------
def physics_mode():
    how, diff = M3E.mp9.agreement(M3E.mp9.build(), M3E.PHYS_P9)
    return dict(I4=dict(hashes_ok=not frozen_mismatches(), rebuilt=how, rebuilt_ok=how != "differs",
                        n_differences=len(diff), first_differences=diff[:5], depth=DEPTH["delta"]),
                I6=i6_check(), I7=i7_check())


def smoke(topology=True):
    issues = []
    s = SMOKE_SEED
    for sd in (10, 360):
        bird = JitterBird(s, sd)
        if not bird.retina_same:
            issues.append(f"retina axes changed at {sd} degrees")
        for name in ("p9", "p9q"):
            d = replace(BASE[name], n_tuned=30, K=20, R=4, topology=topology)
            CAPTURE.clear()
            r = m3.simulate(d, s, bird=bird, conditions=conditions_of(sd))
            u, (C, keep, ana) = CAPTURE["u"], CAPTURE["C"]
            if np.max(np.abs(u[:, :10] - u[:, 10:])) > M3E.I2_TOL:
                issues.append(f"{name} at {sd}: compass modulation differs between n and -n")
            if m3.fingerprint(C[keep][:, :, ana].mean(2).T) != r["conditions"]["compass"]["fingerprint"]:
                issues.append(f"{name} at {sd}: captured population differs from the recorded one")
            dec = decode(C[keep][:, :, ana], bird.dirs(d.K))
            if not (0.0 <= dec["median_error_deg"] <= 90.0):
                issues.append(f"{name} at {sd}: decoder out of range")
            for cond, rec in r["conditions"].items():
                if cond != "shuffled" and not (rec["counts_ok"] and rec["rates_ok"] and rec["finite"]):
                    issues.append(f"bad record {name} {sd} {cond}")
    if not M3E.i3_check()["ok"]:
        issues.append("I3 failed")
    if not i7_check()["ok"]:
        issues.append("I7 failed")
    return issues


def _job(args):
    name, seed, out = args
    path = os.path.join(out, name, f"seed_{seed}.json")
    if os.path.exists(path):
        return name, seed, 0.0
    t0 = time.time()
    d, sd = CELLS[name]
    bird = JitterBird(seed, sd)
    CAPTURE.clear()
    r = m3.simulate(d, seed, bird=bird, conditions=conditions_of(sd))
    C, keep, ana = CAPTURE["C"]
    Y = C[keep][:, :, ana]
    r["decoder"] = decode(Y, bird.dirs(d.K))
    r["decoder"]["population_matches_record"] = m3.fingerprint(Y.mean(2).T) == r["conditions"]["compass"]["fingerprint"]
    r["code_dims"] = dict(tail45=tail45(CAPTURE["u"]))
    r.update(cell=name, sd=sd, design=asdict(d), code=CODE_HASHES, retina_same=bird.retina_same)
    if d.pattern in PATTERNS:
        r["I2"] = M3E.LAST_PARITY.pop((int(seed), m3.design_key(d)))
    r["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    m3.write_json_atomic(path, r)
    return name, seed, time.time() - t0


def run_jobs(cells, seeds, out, workers, max_hours):
    """Missing (cell, seed) jobs, the cells of p9 first. At the time limit no new job starts, queued jobs are cancelled
    and the running ones finish; a worker that dies stops the run with an error."""
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    order = sorted(cells, key=lambda c: CELLS[c][0].pattern != "p9")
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
                    if done % 50 == 0 or done == len(jobs):
                        print(f"{done}/{len(jobs)} jobs, {time.time() - t0:.0f} s", flush=True)
        except BrokenProcessPool:
            sys.exit("a worker process died (out of memory?); rerun the same command, with fewer --workers if it repeats")
    if done < len(jobs):
        print("stopped at the time limit; rerun the same command to continue", flush=True)
        return False
    return True


def write_invariants(out):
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
        inv["I3"] = M3E.i3_check()
    if "I4" not in inv:
        inv["I4"] = physics_mode()["I4"]
    if "I6" not in inv:
        inv["I6"] = i6_check()
    if "I7" not in inv:
        inv["I7"] = i7_check()
    m3.write_json_atomic(path, inv, indent=1)
    return inv


def invariants_ok(inv):
    return bool(M3E.i1_ok(inv["I1"])[0] and inv["I3"]["ok"] and inv["I4"]["hashes_ok"] and inv["I4"]["rebuilt_ok"]
                and inv["I6"]["ok"] and inv["I7"]["ok"])


def metadata(mode):
    import scipy
    meta = m3.metadata(mode)
    meta.update(study="MAG-S3f", protocol=PROTOCOL_VERSION, code=CODE_HASHES, scipy=scipy.__version__,
                own_files={f: file_sha256(os.path.join(HERE, f)) for f in OWN_FILES if os.path.exists(os.path.join(HERE, f))},
                cells={k: dict(design=asdict(v[0]), sd=v[1]) for k, v in CELLS.items()})
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("physics", "smoke", "run"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--cells", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--no-topology", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    meta = metadata(a.mode)
    if a.mode == "physics":
        res = physics_mode()
        m3.write_json_atomic(os.path.join(a.out, "physics_s3f.json"), res, indent=1)
        meta["ok"] = bool(res["I4"]["hashes_ok"] and res["I4"]["rebuilt_ok"] and res["I6"]["ok"] and res["I7"]["ok"])
        print(json.dumps(dict(I4=res["I4"]["rebuilt"], I6=res["I6"]["ok"], I7=res["I7"]["ok"],
                              decoder=res["I7"]["axial_code"]["median_error_deg"],
                              random=res["I7"]["no_direction"]["median_error_deg"]), indent=1))
        rc = 0 if meta["ok"] else 1
    elif a.mode == "smoke":
        issues = smoke(topology=not a.no_topology)
        meta["issues"] = issues
        print(json.dumps(dict(issues=issues), indent=1))
        rc = 1 if issues else 0
    else:
        seeds = M3E.parse_seeds(a.seeds) if a.seeds else list(SEEDS)
        cells = a.cells.split(",") if a.cells else list(CELLS)
        unknown = [c for c in cells if c not in CELLS]
        if unknown:
            sys.exit("unknown cells: " + ", ".join(unknown))
        meta.update(seeds=seeds, run_cells=cells)
        meta["invariants_ok"] = invariants_ok(write_invariants(a.out))
        meta["complete"] = run_jobs(cells, seeds, a.out, a.workers, a.max_hours)
        rc = 0 if meta["complete"] else 3
    meta["seconds"] = round(time.time() - t0, 1)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    m3.write_json_atomic(os.path.join(a.out, f"meta_{a.mode}_{stamp}.json"), meta, indent=1)
    if a.mode == "run" and meta["complete"] and sorted(cells) == sorted(CELLS):
        m3.write_json_atomic(os.path.join(a.out, "run_complete.json"),
                             dict(seeds=seeds, code=CODE_HASHES, meta=f"meta_run_{stamp}.json"), indent=1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
