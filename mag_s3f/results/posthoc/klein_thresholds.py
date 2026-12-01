#!/usr/bin/env python3
"""Post-hoc (not pre-registered) check of MAG-S3f: why the frozen rule labels some codes Klein, and how the RP2/Klein
split moves with the thresholds of the rule. Reads the stored bars and null of every record; nothing is recomputed
from spikes. Usage: python3 -I klein_thresholds.py RUN OUT_JSON"""
import glob
import json
import os
import sys

import numpy as np

RUN, OUT = sys.argv[1], sys.argv[2]
SIG = {(0, 0, None): "point", (1, 0, None): "ring", (0, 1, True): "sphere", (2, 1, True): "torus",
       (1, 1, False): "rp2", (2, 1, False): "klein"}


def decide(raw, rel, null, ormin=0.9):
    longest = max([x for z in ("Z2", "Z3") for h in ("H1", "H2") for x in raw["bars"][z][h]] or [0.0])
    th = {z: {h: max(rel * longest, null * raw["null"][z][h]) for h in ("H1", "H2")} for z in ("Z2", "Z3")}
    b1 = sum(x > th["Z2"]["H1"] for x in raw["bars"]["Z2"]["H1"])
    b2 = sum(x > th["Z2"]["H2"] for x in raw["bars"]["Z2"]["H2"])
    h2z2, h2z3 = raw["bars"]["Z2"]["H2"], raw["bars"]["Z3"]["H2"]
    ratio = h2z3[0] / h2z2[0] if h2z2 and h2z3 and h2z2[0] > 0 else 0.0
    orient = None if b2 == 0 else bool(ratio >= ormin)
    return SIG.get((int(b1), int(b2), orient), "other")


recs = {}
for cell in sorted(os.listdir(RUN)):
    if not os.path.isdir(os.path.join(RUN, cell)):
        continue
    for p in sorted(glob.glob(os.path.join(RUN, cell, "seed_*.json"))):
        r = json.load(open(p))
        for cond, c in r["conditions"].items():
            t = c.get("topology")
            if t and "bars" in t:
                recs.setdefault((cell, cond), []).append(t)

# 1. Anatomy of the Klein label: the second Z2 H1 bar relative to the longest bar, and whether it is also a Z3 loop
def anatomy(ts):
    out = {}
    for lab in ("rp2", "klein"):
        sel = [t for t in ts if t["shape"] == lab]
        if not sel:
            continue
        r2 = np.array([t["bars"]["Z2"]["H1"][1] / t["longest"] for t in sel])
        same = np.mean([abs(t["bars"]["Z2"]["H1"][1] - t["bars"]["Z3"]["H1"][1]) < 1e-6 for t in sel])
        out[lab] = dict(n=len(sel), second_h1_over_longest=dict(q10=float(np.quantile(r2, .1)), median=float(np.median(r2)),
                        q90=float(np.quantile(r2, .9))), share_second_loop_also_in_Z3=float(same),
                        share_within_0_40_to_0_45=float(np.mean((r2 > .4) & (r2 <= .45))))
    return out


KEY = ["gate/rp2", "gate/sphere", "gate/compass", "mags2_s10/compass", "mags2_s360/compass", "p9_s10/compass",
       "p9_s40/compass", "p9_s60/compass", "p9_s360/compass", "p9q_s360/compass", "p9_s360_depth/compass",
       "p9_s60_depth/compass"]
res = dict(anatomy={k: anatomy(recs[tuple(k.split("/"))]) for k in KEY})

# 2. Labels under other thresholds (frozen: rel 0.4, null 4.0, orientability 0.9)
grid = [(rel, nf) for rel in (0.35, 0.40, 0.45, 0.50, 0.55) for nf in (3.0, 4.0, 5.0)]
sens = {}
for rel, nf in grid:
    row = {}
    for k in KEY:
        labs = [decide(t, rel, nf) for t in recs[tuple(k.split("/"))]]
        row[k] = dict(rp2=labs.count("rp2"), klein=labs.count("klein"), sphere=labs.count("sphere"))
    false = 0
    for (cell, cond), ts in recs.items():
        if cond in ("shuffled", "polar"):
            false = max(false, sum(decide(t, rel, nf) == "rp2" for t in ts))
    row["max_false_rp2_per_control_cell"] = false
    sens[f"rel{rel}_null{nf}"] = row
res["sensitivity"] = sens
json.dump(res, open(OUT, "w"), indent=1)

print("ANATOMY (second Z2 H1 bar / longest bar)")
for k, v in res["anatomy"].items():
    print(" ", k, {lab: (d["n"], round(d["second_h1_over_longest"]["median"], 3), round(d["share_second_loop_also_in_Z3"], 2),
                        round(d["share_within_0_40_to_0_45"], 2)) for lab, d in v.items()})
print("\nRP2 / Klein under other thresholds")
hdr = ["gate/rp2", "gate/sphere", "gate/compass", "mags2_s10/compass", "p9_s10/compass", "p9_s40/compass",
       "p9_s360/compass", "p9q_s360/compass", "p9_s360_depth/compass"]
print("  setting           " + " | ".join(h.split("/")[0][:13] for h in hdr) + " | falseRP2")
for s, row in sens.items():
    cells = []
    for h in hdr:
        x = row[h]
        cells.append(f"{x['sphere'] if h == 'gate/sphere' else x['rp2']:3d}/{x['klein']:2d}")
    print(f"  {s:17s} " + " | ".join(f"{c:>13s}" for c in cells) + f" | {row['max_false_rp2_per_control_cell']}")
