#!/usr/bin/env python3
"""
MAG-S3f - constants of the realistic modulation depth.

For the pattern p9 and each jitter level of the depth cells, delta_sigma is the median over the trial birds 9601-9620
of the median over the 200 tuned neurons of the ratio of the neuron input range before normalisation at sigma to the
range at 10 degrees. The range is taken over the closed grid of 2000 directions together with the 800 presented
directions, as the frozen modulation of MAG-S3 takes it. Writes depth_p9.json; --check recomputes and compares.

Usage
  python3 -I make_delta.py [--check] [--workers N]
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TRIAL_SEEDS = tuple(range(9601, 9621))
DEPTH_LEVELS = (40, 60, 360)
REF_SD = 10
OUT = "depth_p9.json"


def _s3e():
    if "mag_s3e" in sys.modules:
        return sys.modules["mag_s3e"]
    spec = importlib.util.spec_from_file_location("mag_s3e", os.path.join(HERE, "mag_s3e.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mag_s3e"] = mod
    spec.loader.exec_module(mod)
    return mod


def ranges(seed, sd):
    """Input range of each of the 200 tuned neurons for p9 at jitter sd (degrees)."""
    M = _s3e()
    m2, m3 = M.m2, M.m3
    bird = m3.Bird(seed)
    bird.R = m2.retina(replace(m3.P2, jitter_deg=float(sd)), m3.rng_for(seed, 1))[1]
    allx = np.vstack([bird.grid, bird.dirs(m3.REFERENCE.K)])
    s = m3.neuron_input(bird, m3.REFERENCE.n_tuned, "p9", allx)
    return s.max(1) - s.min(1)


def _bird(seed):
    base = ranges(seed, REF_SD)
    return seed, {sd: float(np.median(ranges(seed, sd) / base)) for sd in DEPTH_LEVELS}


def build(workers=1):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        per = dict(ex.map(_bird, TRIAL_SEEDS))
    delta = {str(sd): float(np.median([per[s][sd] for s in TRIAL_SEEDS])) for sd in DEPTH_LEVELS}
    return dict(rule="median over trial birds of the median over tuned neurons of range(sigma) / range(10 deg), p9",
                trial_seeds=list(TRIAL_SEEDS), ref_sd=REF_SD, delta=delta,
                per_bird={str(s): {str(k): v for k, v in per[s].items()} for s in TRIAL_SEEDS})


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    out = build(workers)
    path = os.path.join(HERE, OUT)
    if "--check" in sys.argv:
        stored = json.load(open(path))
        sys.path.insert(0, HERE)
        how, diff = _s3e().mp9.agreement(out, stored)
        print(f"{OUT}: {how}" + (f", first differences {diff[:3]}" if diff else ""))
        sys.exit(0 if how != "differs" else 1)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["delta"]))


if __name__ == "__main__":
    main()
