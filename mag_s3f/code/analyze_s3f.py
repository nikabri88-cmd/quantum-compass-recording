#!/usr/bin/env python3
"""
MAG-S3f - frozen analysis.   Protocol version 0.3.

Reads a run folder of mag_s3f.py (RUN/<cell>/seed_<k>.json, RUN/invariants.json, RUN/meta_run_*.json) and writes
RUN/results.json: validity, invariants I1-I7, the atlas gate, expectations Q1-Q3, hypotheses H1-H3, supporting analyses
S1-S4, exploratory tables E1-E5 and a note on multiplicity.

Verdicts. Invariants get "ok" or "error"; the run is valid when every invariant is ok and no input is missing.
Q1-Q3 and H1-H3 get "met", "not met" or "untestable" with a reason. H1 and H2 rest on the atlas gate of cell gate (the
frozen pipeline labels the atlas RP2 as RP2 and the atlas sphere as a sphere in at least 160 of 200 birds); H3 does
not. Q1-Q3 are reported and close nothing. An invalid run keeps its numbers, and its hypotheses become untestable.

Labels are the shapes of the frozen MAG-S2 pipeline. "RP2" means the label rp2 alone; a Klein label is not RP2.

Usage
  python3 -I analyze_s3f.py RUN [--seeds 501-700]
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if "mag_s3f" in sys.modules:
    F = sys.modules["mag_s3f"]
else:
    _spec = importlib.util.spec_from_file_location("mag_s3f", os.path.join(HERE, "mag_s3f.py"))
    F = importlib.util.module_from_spec(_spec)
    sys.modules["mag_s3f"] = F
    _spec.loader.exec_module(F)
M3E, m2, m3 = F.M3E, F.m2, F.m3

OK, ERROR = "ok", "error"
MET, NOT_MET, UNTESTABLE = "met", "not met", "untestable"
GATE_NEED = 160         # of 200: atlas RP2 labelled RP2 and atlas sphere labelled sphere in cell gate
H1_NEED = 160           # of 200: p9 compass RP2 at 360 degrees
Q1_MAX = 2              # of 200: polar control and shuffled data labelled RP2, in every cell
Q2_NEED = 160           # of 200: MAG-S2 compass RP2 at every level
Q3_MAX = 10             # of 200: p9 compass RP2 at 10 degrees
S3_NEED = 160
ALPHA = 0.05
AUC_MIN = 0.75
N_BOOT = 2000
BOOT_SEED = 41          # numpy generator of the bird bootstrap of H2: rng_for(BOOT_SEED, 1)
FROZEN_FACTORS = (m3.P2.rel_factor, m3.P2.null_factor)
LEVELS = F.LEVELS
MAIN = ("p9", "p9q", "mags2")


def scaled(n, k200):
    """A threshold given for 200 birds, for n birds (the same share, rounded up for a minimum)."""
    return math.ceil(k200 * n / 200 - 1e-9)


def scaled_max(n, k200):
    return math.floor(k200 * n / 200 + 1e-9)


# --------------------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------------------
def cp_interval(k, n):
    if n == 0:
        return [None, None]
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return [float(ci.low), float(ci.high)]


def mcnemar(a, b, two_sided=False):
    """Exact McNemar test over paired birds (a, b: lists of bools, None for a missing record). One-sided: A more
    frequent than B, p = P(Bin(n10 + n01, 1/2) >= n10); two-sided: the exact binomial two-sided p."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n10 = sum(1 for x, y in pairs if x and not y)
    n01 = sum(1 for x, y in pairs if y and not x)
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(n10, n, 0.5, alternative="two-sided" if two_sided else "greater").pvalue)
    k = len(pairs)
    return dict(n_pairs=k, n10=n10, n01=n01, p=p, sides="two" if two_sided else "one",
                share_a=sum(x for x, _ in pairs) / k if k else None, share_b=sum(y for _, y in pairs) / k if k else None)


def wilcoxon_two_sided(x, y):
    """Two-sided Wilcoxon signed-rank test of x - y over paired birds; missing values dropped, zero differences
    dropped (zero_method wilcox), the normal approximation with tie correction when ties or zeros occur and the exact
    distribution otherwise (scipy method auto). With no non-zero difference p = 1."""
    pairs = [(u, v) for u, v in zip(x, y) if is_num(u) and is_num(v)]
    d = np.array([u - v for u, v in pairs], dtype=float)
    nz = d[d != 0]
    out = dict(n_pairs=len(pairs), n_nonzero=int(nz.size), n_a_higher=int((nz > 0).sum()), n_b_higher=int((nz < 0).sum()),
               median_difference=float(np.median(d)) if d.size else None,
               median_a=float(np.median([u for u, _ in pairs])) if pairs else None,
               median_b=float(np.median([v for _, v in pairs])) if pairs else None)
    if nz.size == 0:
        out.update(statistic=None, p=1.0)
    else:
        r = stats.wilcoxon(nz, zero_method="wilcox", correction=False, alternative="two-sided", method="auto")
        out.update(statistic=float(r.statistic), p=float(r.pvalue))
    return out


def auc(score, label):
    """Area under the ROC curve of score for label True (Mann-Whitney, ties count one half). None with one class."""
    s = np.asarray(score, dtype=float)
    y = np.asarray(label, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = stats.rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_bootstrap(per_bird, n_boot=N_BOOT, seed=BOOT_SEED):
    """AUC over all records and its 95% percentile interval over a bootstrap of birds. per_bird: list over birds of
    lists of (score, label) records. Replicates in which all records carry one label are dropped and counted."""
    rng = m3.rng_for(seed, 1)
    flat = [r for b in per_bird for r in b]
    point = auc([r[0] for r in flat], [r[1] for r in flat])
    reps, dropped = [], 0
    nb = len(per_bird)
    for _ in range(n_boot):
        idx = rng.integers(0, nb, nb)
        rec = [r for i in idx for r in per_bird[i]]
        a = auc([r[0] for r in rec], [r[1] for r in rec])
        if a is None:
            dropped += 1
        else:
            reps.append(a)
    ci = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))] if reps else [None, None]
    return dict(auc=point, ci95=ci, n_boot=n_boot, n_dropped=dropped, n_records=len(flat),
                n_positive=sum(1 for r in flat if r[1]))


def cochran_armitage_exact(k, n, scores=None):
    """Exact Cochran-Armitage trend test of the shares k_i / n_i over ordered groups with scores (ranks 1, 2, ... by
    default). Conditional on the total of successes, T = sum of scores of the successes has the multivariate
    hypergeometric law; p_increase = P(T >= t_obs), p_decrease = P(T <= t_obs), two-sided = min(1, 2 min of both).
    The groups are treated as independent, although the birds are shared."""
    k, n = [int(x) for x in k], [int(x) for x in n]
    scores = list(range(1, len(k) + 1)) if scores is None else [int(s) for s in scores]
    K, N = sum(k), sum(n)
    t_obs = sum(s * x for s, x in zip(scores, k))
    out = dict(k=k, n=n, scores=scores, t=t_obs, shares=[x / m if m else None for x, m in zip(k, n)])
    if K == 0 or K == N:
        out.update(p_increase=1.0, p_decrease=1.0, p_two_sided=1.0)
        return out
    smin = min(scores)
    sc = [s - smin for s in scores]                      # shift scores to start at 0
    tmax = sum(s * m for s, m in zip(sc, n))
    dist = np.zeros((K + 1, tmax + 1))                   # weights over (successes so far, shifted score so far)
    dist[0, 0] = 1.0
    for s, m in zip(sc, n):
        w = stats.binom.pmf(np.arange(m + 1), m, 0.5)    # C(m, j) up to a common factor
        new = np.zeros_like(dist)
        for j in range(min(m, K) + 1):
            if w[j] == 0:
                continue
            sh = j * s
            new[j:, sh:] += w[j] * dist[:K + 1 - j, :tmax + 1 - sh]
        dist = new
    row = dist[K]
    row = row / row.sum()
    t_shift = t_obs - smin * K
    p_inc = float(row[t_shift:].sum())
    p_dec = float(row[:t_shift + 1].sum())
    out.update(p_increase=min(1.0, p_inc), p_decrease=min(1.0, p_dec), p_two_sided=min(1.0, 2 * min(p_inc, p_dec)))
    return out


def median_iqr(v):
    v = sorted(x for x in v if is_num(x))
    if not v:
        return None
    q = lambda p: float(np.percentile(v, p))     # noqa: E731
    return dict(median=q(50), q25=q(25), q75=q(75), n=len(v))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def all_finite(x):
    if isinstance(x, dict):
        return all(all_finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(all_finite(v) for v in x)
    if isinstance(x, float):
        return math.isfinite(x)
    return True


# --------------------------------------------------------------------------------------------------------------
# Reading a run
# --------------------------------------------------------------------------------------------------------------
def expected_conditions(name):
    d, sd = F.CELLS[name]
    conds = list(F.conditions_of(sd))
    if d.topology:
        conds += ["shuffled"] + list(d.atlas)
    return conds


def load_run(run, seeds):
    recs, issues = {}, []
    want = {name: json.dumps(json.loads(json.dumps(F.asdict(v[0]))), sort_keys=True) for name, v in F.CELLS.items()}
    for name, (d, sd) in F.CELLS.items():
        recs[name] = {}
        for s in seeds:
            path = os.path.join(run, name, f"seed_{s}.json")
            if not os.path.exists(path):
                issues.append(f"missing record {name} seed {s}")
                continue
            try:
                with open(path) as fh:
                    r = json.load(fh)
            except ValueError as exc:
                issues.append(f"record {name}/{s} is not JSON: {exc}")
                continue
            recs[name][s] = r
            if r.get("cell") != name or r.get("seed") != s or r.get("sd") != sd:
                issues.append(f"record {name}/{s} names another cell, bird or jitter")
            if json.dumps(r.get("design"), sort_keys=True) != want[name]:
                issues.append(f"record {name}/{s} has another design")
            if r.get("code") != F.CODE_HASHES:
                issues.append(f"record {name}/{s} was written by other code")
    extra = sorted(set(os.path.basename(p) for p in glob.glob(os.path.join(run, "*")) if os.path.isdir(p))
                   - set(F.CELLS))
    if extra:
        issues.append("unexpected cell folders: " + ", ".join(extra))
    return recs, issues


def read_invariants(run):
    path = os.path.join(run, "invariants.json")
    if not os.path.exists(path):
        return None, ["invariants.json missing"]
    with open(path) as fh:
        inv = json.load(fh)
    return inv, ([] if inv.get("code") == F.CODE_HASHES else ["invariants.json was written by other code"])


def check_meta(run, seeds):
    metas = sorted(glob.glob(os.path.join(run, "meta_run_*.json")))
    if not metas:
        return None, ["no meta_run file"]
    with open(metas[-1]) as fh:
        meta = json.load(fh)
    issues = []
    if not meta.get("complete"):
        issues.append("the newest meta_run file reports an incomplete run")
    if sorted(meta.get("seeds") or []) != sorted(seeds):
        issues.append("the newest meta_run file lists other birds")
    if (meta.get("code") or {}) != F.CODE_HASHES:
        issues.append("the newest meta_run file was written by other code")
    if sorted(meta.get("run_cells") or []) != sorted(F.CELLS):
        issues.append("the newest meta_run file lists other cells")
    return meta, issues


# --------------------------------------------------------------------------------------------------------------
# Invariants
# --------------------------------------------------------------------------------------------------------------
def invariants(inv, recs):
    out = {}
    if inv is None:
        for k in ("I1", "I3", "I4", "I6", "I7"):
            out[k] = dict(verdict=ERROR, reason="invariants.json missing")
    else:
        ok1, how1 = M3E.i1_ok(inv.get("I1"))
        out["I1"] = dict(verdict=OK if ok1 else ERROR, how=how1)
        i3 = inv.get("I3") or {}
        out["I3"] = dict(verdict=OK if i3.get("ok") is True else ERROR,
                         how="bitwise" if i3.get("fingerprint_ok") is True else ("tolerance" if i3.get("ok") else None),
                         bars_max_abs_diff=i3.get("bars_max_abs_diff"), null_max_abs_diff=i3.get("null_max_abs_diff"))
        i4 = inv.get("I4") or {}
        out["I4"] = dict(verdict=OK if (i4.get("hashes_ok") is True and i4.get("rebuilt_ok") is True) else ERROR,
                         hashes_ok=i4.get("hashes_ok"), how=i4.get("rebuilt"), depth=i4.get("depth"))
        i6 = inv.get("I6") or {}
        out["I6"] = dict(verdict=OK if i6.get("ok") is True else ERROR,
                         **{k: i6.get(k) for k in ("same_at_10", "axes_same", "molecules_turn", "seeds")})
        i7 = inv.get("I7") or {}
        out["I7"] = dict(verdict=OK if i7.get("ok") is True else ERROR,
                         axial_code=(i7.get("axial_code") or {}).get("median_error_deg"),
                         no_direction=(i7.get("no_direction") or {}).get("median_error_deg"))
    bad2, worst2, n2 = [], dict(max_diff=0.0, max_abs=0.0), 0
    bad5, relabelled, bad6 = [], [], []
    for name, (d, sd) in F.CELLS.items():
        for s, r in recs.get(name, {}).items():
            where = f"{name}/seed_{s}"
            if r.get("retina_same") is not True:
                bad6.append(where)
            if d.pattern in F.PATTERNS:
                n2 += 1
                i2 = r.get("I2") or {}
                md, ma = i2.get("max_diff"), i2.get("max_abs")
                if not (is_num(md) and md <= M3E.I2_TOL and is_num(ma) and ma <= 0.5 + 1e-12):
                    bad2.append(where)
                for k, x in (("max_diff", md), ("max_abs", ma)):
                    if is_num(x):
                        worst2[k] = max(worst2[k], x)
            dec = r.get("decoder") or {}
            if not (dec.get("population_matches_record") is True and is_num(dec.get("median_error_deg"))
                    and is_num(dec.get("share_over_30")) and dec.get("n") == d.K * d.R):
                bad5.append(f"{where}: decoder missing or not on the recorded population")
            if not is_num((r.get("code_dims") or {}).get("tail45")):
                bad5.append(f"{where}: code dimension missing")
            conds = r.get("conditions") or {}
            for cname in expected_conditions(name):
                c = conds.get(cname)
                if c is None:
                    bad5.append(f"{where}/{cname}: missing")
                    continue
                if cname != "shuffled" and not (c.get("counts_ok") is True and c.get("rates_ok") is True):
                    bad5.append(f"{where}/{cname}: failed its checks")
                if c.get("finite") is not True or not all_finite(c):
                    bad5.append(f"{where}/{cname}: not finite")
                top = c.get("topology")
                if d.topology and top is None:
                    bad5.append(f"{where}/{cname}: no topology")
                elif top and top.get("shape") == "too_few":
                    if not (isinstance(top.get("n_cells"), int) and top["n_cells"] < m3.MIN_CELLS_TOPOLOGY):
                        bad5.append(f"{where}/{cname}: too_few with enough cells")
                elif top:
                    try:
                        again = m2.decide(top, *FROZEN_FACTORS)["shape"]
                    except Exception as exc:                   # missing bars or null
                        bad5.append(f"{where}/{cname}: {exc!r}")
                        continue
                    if again != top.get("shape"):
                        relabelled.append(f"{where}/{cname}")
            unexpected = sorted(set(conds) - set(expected_conditions(name)))
            if unexpected:
                bad5.append(f"{where}: unexpected conditions {unexpected}")
    out["I2"] = dict(verdict=OK if (n2 and not bad2) else ERROR, worst=worst2, n_records=n2, problems=bad2[:20],
                     n_problems=len(bad2))
    out["I5"] = dict(verdict=OK if not (bad5 or relabelled) else ERROR, problems=bad5[:20], relabelled=relabelled[:20],
                     n_problems=len(bad5) + len(relabelled))
    if "I6" in out and bad6:
        out["I6"].update(verdict=ERROR, records_with_other_axes=bad6[:20], n_records_with_other_axes=len(bad6))
    return {k: out[k] for k in ("I1", "I2", "I3", "I4", "I5", "I6", "I7")}


# --------------------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------------------
def rec_of(recs, cell, s):
    return recs.get(cell, {}).get(s)


def label(recs, cell, cond, s):
    r = rec_of(recs, cell, s)
    t = ((r or {}).get("conditions") or {}).get(cond, {}).get("topology") if r else None
    return t.get("shape") if t else None


def labels(recs, cell, cond, seeds):
    return [label(recs, cell, cond, s) for s in seeds]


def is_rp2(lab):
    return [None if x is None else x == "rp2" for x in lab]


def table(lab):
    n = sum(1 for x in lab if x is not None)
    counts = {}
    for x in lab:
        if x is not None:
            counts[x] = counts.get(x, 0) + 1
    r, k = counts.get("rp2", 0), counts.get("klein", 0)
    return dict(n=n, counts=counts, rp2=r, rp2_ci95=cp_interval(r, n), klein=k, other=n - r - k)


def decoder(recs, cell, s, key="median_error_deg"):
    r = rec_of(recs, cell, s)
    x = ((r or {}).get("decoder") or {}).get(key)
    return x if is_num(x) else None


def tail(recs, cell, s):
    r = rec_of(recs, cell, s)
    x = ((r or {}).get("code_dims") or {}).get("tail45")
    return x if is_num(x) else None


def klein_signatures(recs, cell, cond, seeds):
    out = {}
    for s in seeds:
        r = rec_of(recs, cell, s)
        t = ((r or {}).get("conditions") or {}).get(cond, {}).get("topology") if r else None
        if t and t.get("shape") == "klein":
            key = ",".join(str(x) for x in t.get("signature", []))
            out[key] = out.get(key, 0) + 1
    return out


# --------------------------------------------------------------------------------------------------------------
# Gate, expectations, hypotheses, supporting and exploratory analyses
# --------------------------------------------------------------------------------------------------------------
def analyse(recs, seeds):
    n = len(seeds)
    tabs = {}
    for name in F.CELLS:
        for cond in expected_conditions(name):
            tabs[f"{name}/{cond}"] = table(labels(recs, name, cond, seeds))
    rp2 = lambda cell, cond="compass": is_rp2(labels(recs, cell, cond, seeds))   # noqa: E731

    need_gate = scaled(n, GATE_NEED)
    g_rp2, g_sph = tabs["gate/rp2"]["rp2"], tabs["gate/sphere"]["counts"].get("sphere", 0)
    gate_open = bool(g_rp2 >= need_gate and g_sph >= need_gate)
    gate = dict(cell="gate", atlas_rp2=g_rp2, atlas_sphere=g_sph, n=n, need=need_gate, open=gate_open)
    closed = "atlas gate closed"

    # expectations
    lim1 = scaled_max(n, Q1_MAX)
    per_cell = {}
    for name in F.CELLS:
        row = dict(shuffled_rp2=tabs[f"{name}/shuffled"]["rp2"], limit=lim1)
        if f"{name}/polar" in tabs:
            row["polar_rp2"] = tabs[f"{name}/polar"]["rp2"]
        row["ok"] = bool(row["shuffled_rp2"] <= lim1 and row.get("polar_rp2", 0) <= lim1)
        per_cell[name] = row
    need2 = scaled(n, Q2_NEED)
    q2 = {f"s{sd}": tabs[f"mags2_s{sd}/compass"]["rp2"] for sd in LEVELS}
    lim3 = scaled_max(n, Q3_MAX)
    q3 = tabs["p9_s10/compass"]["rp2"]
    expectations = dict(
        Q1=dict(verdict=MET if all(v["ok"] for v in per_cell.values()) else NOT_MET, per_cell=per_cell),
        Q2=dict(verdict=MET if all(v >= need2 for v in q2.values()) else NOT_MET, mags2_rp2=q2, need=need2, n=n),
        Q3=dict(verdict=MET if q3 <= lim3 else NOT_MET, p9_s10_rp2=q3, limit=lim3, n=n))

    # hypotheses
    def gated(met):
        return dict(verdict=(MET if met else NOT_MET)) if gate_open else dict(verdict=UNTESTABLE, reason=closed)
    need1 = scaled(n, H1_NEED)
    h1_count = tabs["p9_s360/compass"]["rp2"]
    h1_test = mcnemar(rp2("p9_s360"), rp2("p9_s10"))
    H1 = dict(gated(h1_count >= need1 and h1_test["p"] <= ALPHA), p9_s360_rp2=h1_count,
              p9_s360_rp2_ci95=cp_interval(h1_count, tabs["p9_s360/compass"]["n"]), need=need1, n=n,
              p9_s10_rp2=tabs["p9_s10/compass"]["rp2"], mcnemar_360_over_10=h1_test, alpha=ALPHA)

    per_bird = []
    for s in seeds:
        rows = []
        for sd in LEVELS:
            t, lab = tail(recs, f"p9_s{sd}", s), label(recs, f"p9_s{sd}", "compass", s)
            if t is not None and lab is not None:
                rows.append((t, lab == "rp2"))
        per_bird.append(rows)
    h2 = auc_bootstrap(per_bird)
    if h2["auc"] is None:
        H2 = dict(verdict=UNTESTABLE, reason="all p9 compass records carry one label (all RP2 or none)", **h2)
    else:
        H2 = dict(gated(h2["auc"] >= AUC_MIN and h2["ci95"][0] is not None and h2["ci95"][0] > 0.5),
                  auc_min=AUC_MIN, **h2)

    e10 = [decoder(recs, "p9_s10", s) for s in seeds]
    e360 = [decoder(recs, "p9_s360", s) for s in seeds]
    h3 = wilcoxon_two_sided(e10, e360)
    direction = None
    if h3["median_difference"] is not None and h3["p"] <= ALPHA:
        direction = "error higher with order (10 degrees)" if h3["median_difference"] > 0 or \
            (h3["median_difference"] == 0 and h3["n_a_higher"] > h3["n_b_higher"]) else "error higher with disorder (360 degrees)"
    H3 = dict(verdict=MET if h3["p"] <= ALPHA else NOT_MET, a="p9_s10", b="p9_s360", alpha=ALPHA, direction=direction,
              **h3)
    hyps = dict(H1=H1, H2=H2, H3=H3)

    # supporting
    S1 = {f"s{sd}": dict(rp2=tabs[f"p9q_s{sd}/compass"]["rp2"], ci95=tabs[f"p9q_s{sd}/compass"]["rp2_ci95"],
                         n=tabs[f"p9q_s{sd}/compass"]["n"]) for sd in LEVELS}
    S1["mcnemar_360_over_10"] = mcnemar(rp2("p9q_s360"), rp2("p9q_s10"))
    S2 = cochran_armitage_exact([tabs[f"p9_s{sd}/compass"]["rp2"] for sd in LEVELS],
                                [tabs[f"p9_s{sd}/compass"]["n"] for sd in LEVELS])
    S2["levels_deg"] = list(LEVELS)
    need3 = scaled(n, S3_NEED)
    first = next((sd for sd in LEVELS if tabs[f"p9_s{sd}/compass"]["rp2"] >= need3), None)
    S3 = dict(smallest_level_deg=first, need=need3, n=n,
              rp2_by_level={f"s{sd}": tabs[f"p9_s{sd}/compass"]["rp2"] for sd in LEVELS})
    S4 = {}
    for pat in MAIN:
        for sd in LEVELS:
            cell = f"{pat}_s{sd}"
            S4[cell] = dict(median_error=median_iqr([decoder(recs, cell, s) for s in seeds]),
                            share_over_30=median_iqr([decoder(recs, cell, s, "share_over_30") for s in seeds]),
                            mean_error=median_iqr([decoder(recs, cell, s, "mean_error_deg") for s in seeds]))
    supporting = dict(S1=S1, S2=S2, S3=S3, S4=S4)

    # exploratory
    E2 = {}
    for pat in MAIN:
        for sd in LEVELS:
            cell = f"{pat}_s{sd}"
            t = [tail(recs, cell, s) for s in seeds]
            lab = labels(recs, cell, "compass", seeds)
            E2[cell] = dict(tail45=median_iqr(t),
                            tail45_rp2=median_iqr([x for x, y in zip(t, lab) if y == "rp2"]),
                            tail45_not_rp2=median_iqr([x for x, y in zip(t, lab) if y is not None and y != "rp2"]))
    E2["per_bird_p9"] = {str(s): {f"s{sd}": dict(tail45=tail(recs, f"p9_s{sd}", s),
                                               label=label(recs, f"p9_s{sd}", "compass", s),
                                               median_error=decoder(recs, f"p9_s{sd}", s)) for sd in LEVELS}
                         for s in seeds}
    E3 = dict(source="depth_p9.json (make_delta.py, trial birds 9601-9620, noiseless input of p9)",
              rule=F.DEPTH.get("rule"), delta=F.DEPTH.get("delta"), sha256=F.CODE_HASHES["depth_p9"])
    E4 = {key: klein_signatures(recs, key.split("/")[0], key.split("/")[1], seeds) for key in tabs
          if key.endswith("/compass") or key.endswith("/rp2")}
    E5 = {}
    for sd in F.DEPTH_LEVELS:
        main, dep = f"p9_s{sd}", f"p9_s{sd}_depth"
        E5[f"s{sd}"] = dict(delta=F.CELLS[dep][0].delta, main=tabs[f"{main}/compass"], depth=tabs[f"{dep}/compass"],
                            rp2_main_vs_depth=mcnemar(rp2(main), rp2(dep), two_sided=True),
                            median_error_main=median_iqr([decoder(recs, main, s) for s in seeds]),
                            median_error_depth=median_iqr([decoder(recs, dep, s) for s in seeds]),
                            error_depth_vs_main=wilcoxon_two_sided([decoder(recs, dep, s) for s in seeds],
                                                                   [decoder(recs, main, s) for s in seeds]))
    exploratory = dict(E1=tabs, E2=E2, E3=E3, E4=E4, E5=E5,
                       ren_gate_compass=dict(table=tabs["gate/compass"], median_error=median_iqr(
                           [decoder(recs, "gate", s) for s in seeds])))
    return dict(gate=gate, expectations=expectations, hypotheses=hyps, supporting=supporting, exploratory=exploratory,
                multiplicity="H1-H3 are three tests at their own level 0.05 without correction; Q1-Q3 close nothing; "
                             "S1-S4 and E1-E5 are descriptive or exploratory and decide nothing")


def evaluate(run, seeds):
    recs, issues = load_run(run, seeds)
    inv, inv_issues = read_invariants(run)
    meta, meta_issues = check_meta(run, seeds)
    issues += inv_issues + meta_issues
    invs = invariants(inv, recs)
    valid = not issues and all(v["verdict"] == OK for v in invs.values())
    res = dict(study="MAG-S3f", protocol=F.PROTOCOL_VERSION, valid=valid, input_issues=issues[:50],
               n_input_issues=len(issues), confirmatory=bool(sorted(seeds) == list(F.SEEDS)), seeds=list(seeds),
               invariants=invs)
    res.update(analyse(recs, seeds))
    if not valid:
        for h in res["hypotheses"].values():
            h["verdict"], h["reason"] = UNTESTABLE, "run invalid"
    res.update(analysis_sha256=F.file_sha256(os.path.abspath(__file__)), code=F.CODE_HASHES)
    return res


def _f(x, fmt="{:.1f}"):
    return "-" if x is None else fmt.format(x)


def report(res):
    lines = [f"MAG-S3f, protocol {res['protocol']}, birds {res['seeds'][0]}-{res['seeds'][-1]} "
             f"({'confirmatory' if res['confirmatory'] else 'not the confirmatory set'})",
             f"run valid: {res['valid']}" + ("" if res["valid"] else f" ({res['n_input_issues']} input issues)")]
    lines.append("invariants: " + ", ".join(f"{k} {v['verdict']}" for k, v in res["invariants"].items()))
    g = res["gate"]
    lines.append(f"atlas gate: RP2 {g['atlas_rp2']}/{g['n']}, sphere {g['atlas_sphere']}/{g['n']}, need {g['need']}: "
                 f"{'open' if g['open'] else 'closed'}")
    q = res["expectations"]
    lines.append(f"Q1 false RP2 in controls: {q['Q1']['verdict']}")
    lines.append(f"Q2 MAG-S2 RP2 by level: {q['Q2']['verdict']} " + str(q["Q2"]["mags2_rp2"]))
    lines.append(f"Q3 p9 RP2 at 10 degrees: {q['Q3']['verdict']} ({q['Q3']['p9_s10_rp2']}, limit {q['Q3']['limit']})")
    h = res["hypotheses"]
    t = h["H1"]["mcnemar_360_over_10"]
    lines.append(f"H1 {h['H1']['verdict']}: p9 RP2 at 360 {h['H1']['p9_s360_rp2']}/{h['H1']['n']} (need {h['H1']['need']}),"
                 f" at 10 {h['H1']['p9_s10_rp2']}; discordant {t['n10']}/{t['n01']}, p = {t['p']:.4g}")
    lines.append(f"H2 {h['H2']['verdict']}: AUC {_f(h['H2']['auc'], '{:.3f}')}, 95% "
                 f"[{_f(h['H2']['ci95'][0], '{:.3f}')}, {_f(h['H2']['ci95'][1], '{:.3f}')}], "
                 f"{h['H2']['n_positive']} RP2 of {h['H2']['n_records']} records")
    x = h["H3"]
    lines.append(f"H3 {x['verdict']}: median axial error p9 at 10 {_f(x['median_a'])}, at 360 {_f(x['median_b'])} "
                 f"degrees; higher at 10 in {x['n_a_higher']}, at 360 in {x['n_b_higher']}, p = {x['p']:.4g}"
                 + (f"; {x['direction']}" if x["direction"] else ""))
    s = res["supporting"]
    lines.append(f"S2 trend of p9 RP2: shares {[round(v, 3) for v in s['S2']['shares']]}, "
                 f"p increase {s['S2']['p_increase']:.4g}")
    lines.append(f"S3 smallest level with p9 RP2 >= {s['S3']['need']}: {s['S3']['smallest_level_deg']}")
    lines.append("RP2 of the compass and median of the median axial error by level")
    for pat in MAIN:
        row = []
        for sd in LEVELS:
            cell = f"{pat}_s{sd}"
            me = (s["S4"][cell]["median_error"] or {}).get("median")
            row.append(f"{sd}: {res['exploratory']['E1'][cell + '/compass']['rp2']:3d} {_f(me):>5s}")
        lines.append(f"  {pat:6s} " + " | ".join(row))
    for key, e in res["exploratory"]["E5"].items():
        lines.append(f"  depth {key}: delta {e['delta']}, RP2 {e['depth']['rp2']} (main {e['main']['rp2']}), "
                     f"median error {_f((e['median_error_depth'] or {}).get('median'))} "
                     f"(main {_f((e['median_error_main'] or {}).get('median'))})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    seeds = M3E.parse_seeds(a.seeds) if a.seeds else list(F.SEEDS)
    res = evaluate(a.run, seeds)
    m3.write_json_atomic(os.path.join(a.run, "results.json"), res, indent=1)
    print(report(res))


if __name__ == "__main__":
    main()
