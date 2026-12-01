#!/usr/bin/env python3
"""
MAG-S2c, step 0: inputs of the Julia run, written once and frozen with the protocol.

Reads the RadicalPy 1.0.9 database files of the flavin anion and the tryptophan cation (exported in Colab, hashes
checked), the structure 6PU0 (hash checked), the MAG-S3c reference yields and the p9 yields of MAG-S2b, and writes
mag_s2c_inputs.json with
  - the FAD frame of MAG-S3c, the indole normals, the centroid vectors and the point-dipole tensors of W_C and W_D;
  - step 0b: the rotation of each radical from its database frame to the FAD frame (Wahba fit of tensor axes to ring
    normal and bond directions of 6PU0), its residual angles, and the choice between the two rotations that differ by
    a turn of 180 degrees about the ring normal (by the out-of-plane beta protons);
  - every nucleus of the ladder as (radical, label, multiplicity, gamma, tensor in mT in the FAD frame);
  - the ladder P0, P3, P6, P9, P11, the three cells, the direction grids, the coherent-state samples;
  - check values: MAG-S3c references (I1), exact P3 yields from the Python reference (I2), p9 yields (I3b).

Usage: python3 -I make_inputs.py DB_DIR 6PU0.pdb MAG_S3C_REFS_DIR P9_CSV OUT_JSON
"""
import hashlib
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2c_ref as R  # noqa: E402

DB_SHA = {"flavin_anion.json": "5173ab683762d06c7bf3bfd4630bfdfd45764e7cf93dfa73bbab137b770ab86c",
          "tryptophan_cation.json": "64619bcbcf296bcfe02104ec0675660caa7e79061e023380cb6078b3839d8472"}
PDB_SHA = "39b25015964ecd1f53a09391c7ccd1515c31780c96a9e8861c4346f68e445a3b"
P9_SHA = "55b99b62bbf388d6ab6d30ac664a6618c392b573571f3b8dbe8c2298337c3b93"

# proton order of the ladder: the nine protons of p9 (|a_iso| > 0.4 mT), then H7 and H2 of the indole
PROTONS = [("B", "Hbeta1"), ("B", "H1"), ("B", "H4"), ("A", "H25"), ("A", "H26"), ("A", "H27"), ("A", "H24"),
           ("A", "H29"), ("A", "H30"), ("B", "H7"), ("B", "H2")]
RUNGS = {"P0": 0, "P3": 3, "P6": 6, "P9": 9, "P11": 11}
CELLS = {"C-cry4a": ("W_C", 5.0e6, 3.4e5), "C-own": ("W_C", 5.0e6, 1.2e7), "D-cry4a": ("W_D", 5.0e6, 3.4e5)}
GRID_MAIN = (12, 24)        # Gauss-Legendre nodes in cos(theta) over the sphere (upper half used), phi points
GRID_CHECK = (16, 32)
M_MAX = 8
SEED = 20261129
TOL_DEG = 10.0


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(db_dir, pdb, refs, p9csv, out):
    for f, h in DB_SHA.items():
        assert sha(f"{db_dir}/{f}") == h, f
    assert sha(pdb) == PDB_SHA and sha(p9csv) == P9_SHA
    F, T = R.load_db(db_dir, "flavin_anion"), R.load_db(db_dir, "tryptophan_cation")
    G = R.Geometry(pdb)
    u = R.unit

    # ---- step 0b: rotations -------------------------------------------------------------------------------------
    fad = G.fad
    ring = ("N1", "C2", "N3", "C4", "C4X", "N5", "C5X", "C6", "C7", "C8", "C9", "C9A", "N10", "C10")
    nrm_f = G.plane_normal([fad[a] for a in ring])
    targets_f = dict(N5=nrm_f, H24=G.to_frame(R.h_dir(fad["C6"], fad["C5X"], fad["C7"])),
                     H25=G.to_frame(u(fad["C8M"] - fad["C8"])), H21=G.to_frame(u(fad["C7M"] - fad["C7"])))
    rot_f, res_f = R.wahba({k: R.main_axis(F[k][1]) for k in targets_f}, targets_f)
    # out-of-plane check for the flavin: H29 and H30 (the two large C1' protons) against tetrahedral C1'-H
    c1h = [G.to_frame(v) for v in R.tetra_h(fad["C1'"], fad["N10"], fad["C2'"])]
    rot_f, alt_f, c2_f = R.choose_c2(rot_f, nrm_f, [R.main_axis(F[k][1]) for k in ("H29", "H30")], c1h)

    rots = {"A": rot_f}
    report = dict(FAD=dict(residual_deg=res_f, c2=c2_f))
    trp_rot = {}
    for t, num in R.TRP.items():
        g = lambda a: G.atom("TRP", num, a)                           # noqa: E731
        nrm = G.indole_normal(t)
        targ = dict(N1=nrm, H1=G.to_frame(R.h_dir(g("NE1"), g("CD1"), g("CE2"))),
                    H2=G.to_frame(R.h_dir(g("CD1"), g("NE1"), g("CG"))),
                    H4=G.to_frame(R.h_dir(g("CE3"), g("CD2"), g("CZ3"))),
                    H7=G.to_frame(R.h_dir(g("CZ2"), g("CE2"), g("CH2"))))
        rot, res = R.wahba({k: R.main_axis(T[k][1]) for k in targ}, targ)
        cbh = [G.to_frame(v) for v in R.tetra_h(g("CB"), g("CA"), g("CG"))]
        rot, alt, c2 = R.choose_c2(rot, nrm, [R.main_axis(T["Hbeta1"][1])], cbh)
        trp_rot[t] = (rot, alt)
        report[t] = dict(residual_deg=res, c2=c2)
    worst = max(max(v["residual_deg"].values()) for v in report.values())
    report["max_residual_deg"] = worst
    report["passed"] = bool(worst <= TOL_DEG)

    # ---- nuclei ---------------------------------------------------------------------------------------------------
    def nuc(radical, label, tensor):
        el = (F if radical == "A" else T)[label][0]
        return dict(radical=radical, label=label, mult=R.MULT[el], gamma=R.GAMMA[el], A=tensor.tolist())

    pairs = {}
    for t in R.TRP:
        nrm, r = G.indole_normal(t), G.centroid(t)
        base = [nuc("A", "N5", R.axial(F["N5"][1], [0, 0, 1])), nuc("A", "N10", R.axial(F["N10"][1], [0, 0, 1])),
                nuc("B", "N1", R.axial(T["N1"][1], nrm))]
        variants = {}
        for vname, rb, ra in (("main", trp_rot[t][0], rot_f), ("alt_trp", trp_rot[t][1], rot_f),
                              ("alt_fad", trp_rot[t][0], alt_f)):
            prot = [nuc(side, lab, (ra if side == "A" else rb) @ (F if side == "A" else T)[lab][1]
                        @ (ra if side == "A" else rb).T) for side, lab in PROTONS]
            variants[vname] = prot
        pairs[t] = dict(normal=nrm.tolist(), r_angstrom=r.tolist(), dist_angstrom=float(np.linalg.norm(r)),
                        D_mT=R.dipolar(r).tolist(), nitrogens=base, protons=variants)
    # p9 system of MAG-S2b for I3b: database tensors as they are, no geometry, no dipole
    p9 = dict(nitrogens=[nuc("A", "N5", F["N5"][1]), nuc("A", "N10", F["N10"][1]), nuc("B", "N1", T["N1"][1])],
              protons=[nuc(s, l, (F if s == "A" else T)[l][1]) for s, l in PROTONS[:9]])

    # ---- grids and samples ----------------------------------------------------------------------------------------
    grids = {name: R.ring_grid(*g) for name, g in (("main", GRID_MAIN), ("check", GRID_CHECK))}
    rng = np.random.default_rng(SEED)
    n_nuc = 3 + len(PROTONS)
    cos_t = rng.uniform(-1.0, 1.0, size=(M_MAX, n_nuc))
    phi = rng.uniform(0.0, 2 * np.pi, size=(M_MAX, n_nuc))
    samples = dict(seed=SEED, order=["N5", "N10", "N1"] + [l for _, l in PROTONS],
                   theta=np.arccos(cos_t).tolist(), phi=phi.tolist())

    # ---- check values ---------------------------------------------------------------------------------------------
    fibd = R.fib(1000)
    i1 = {}
    for t in R.TRP:
        for tag in ("", "_noD"):
            ref = json.load(open(f"{refs}/ref_{t}{tag}_none0_cry4a.json"))
            i1[t + tag] = dict(dirs=fibd[:5].tolist(), forward=ref["yp"][:5], sha256=sha(f"{refs}/ref_{t}{tag}_none0_cry4a.json"))
    i2 = {}
    chk_dirs = fibd[[0, 333, 777]]
    for cname, (t, kf, kr) in CELLS.items():
        sysA, sysB = R.split_nuclei(pairs[t]["nitrogens"], pairs[t]["protons"]["main"][:3])
        rp = R.Pair(sysA, sysB, np.array(pairs[t]["D_mT"]))
        i2[cname] = dict(rung="P3", dirs=chk_dirs.tolist(),
                         forward=[rp.exact_yields(n, kf, kr)[0] for n in chk_dirs])
    rows = [l.split(",") for l in open(p9csv) if not l.startswith(("#", "j,"))]
    test = [r for r in rows if r[1] == "test"][:48]
    i3b = dict(kinetics="exponential, k = 1e6 s^-1 for both channels; singlet yield", k=1.0e6,
               dirs=[[float(r[2]), float(r[3]), float(r[4])] for r in test], singlet=[float(r[5]) for r in test],
               csv_sha256=P9_SHA)

    doc = dict(what="MAG-S2c inputs v0.2", B0_mT=0.05, gamma_e=R.GAMMA_E, constants=dict(g_e=R.G_E, mu_B=R.MU_B, mu0=R.MU0),
               sources=dict(db=DB_SHA, pdb=PDB_SHA, p9_csv=P9_SHA), fad_frame=G.R.tolist(),
               step0b=report, pairs=pairs, p9=p9, ladder=RUNGS, proton_order=[l for _, l in PROTONS], cells={k: dict(pair=v[0], k_F=v[1], k_R=v[2]) for k, v in CELLS.items()},
               grids=grids, samples=samples, checks=dict(I1=i1, I2=i2, I3b=i3b))
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps(report, indent=1))
    print("I2", {k: v["forward"] for k, v in i2.items()})
    print("written", out, sha(out))


if __name__ == "__main__":
    main(*sys.argv[1:6])
