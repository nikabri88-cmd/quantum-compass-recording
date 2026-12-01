#!/usr/bin/env python3
"""
MAG-S2c Python reference: geometry, Hamiltonian of the pair in the radical-split form, the exact dense solver and a
prototype of the wavefunction propagator used by the Julia code. Conventions are those of RadicalPy as used by
MAG-S2b and MAG-S3c (checked against the MAG-S3c references to 5e-11):
    H = |gamma_e| sum_k S.A_k.I_k + |gamma_e| S_A.D.S_B + B0 n.( -gamma_e (S_A + S_B) - sum_k gamma_k I_k )
with tensors and fields in mT and gamma in rad s^-1 mT^-1. Kinetics: d rho/dt = -i[H, rho] - k_R/2 {P_S, rho} - k_F rho,
rho(0) = P_S / Z; forward (signal) yield Phi_F = k_F int Tr rho, recombination yield Phi_R = k_R int Tr P_S rho.
"""
import itertools
import json
from math import comb

import numpy as np
import scipy.linalg as sla
from scipy.special import jv

G_E, MU_B, MU0 = 2.00231930436, 9.2740100783e-24, 1.25663706212e-6
GAMMA_E = -176085963023.0 * 1e-3
GAMMA = {"14N": 19337792.0e-3, "1H": 267522187.44e-3}
MULT = {"14N": 3, "1H": 2}
TRP = {"W_C": 318, "W_D": 369}
INDOLE = ["CG", "CD1", "NE1", "CE2", "CD2", "CE3", "CZ2", "CZ3", "CH2"]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def load_db(d, name):
    return {k: (v["element"], np.array(v["hfc"], float)) for k, v in json.load(open(f"{d}/{name}.json"))["data"].items()}


# ---------------------------------------------------------------------------------------------------------------
# Geometry (frame of MAG-S3c)
# ---------------------------------------------------------------------------------------------------------------
class Geometry:
    def __init__(self, pdb):
        self.atoms = {}
        for line in open(pdb):
            if line.startswith(("ATOM", "HETATM")) and line[21] == "A" and line[16] in (" ", "A"):
                key = (line[17:20].strip(), int(line[22:26]), line[12:16].strip())
                self.atoms[key] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        self.fad = {k[2]: v for k, v in self.atoms.items() if k[0] == "FAD"}
        f = self.fad
        self.o = np.mean([f[n] for n in ("N10", "N5", "C9A", "C10", "C5X", "C4X")], axis=0)
        x = unit(f["N10"] - self.o)
        y = 0.5 * (f["C4X"] + f["C10"]) - self.o
        y = unit(y - (y @ x) * x)
        self.R = np.vstack([x, y, np.cross(x, y)])

    def atom(self, res, num, name):
        return self.atoms[(res, num, name)]

    def to_frame(self, v):
        return self.R @ np.asarray(v, float)

    def plane_normal(self, pts):
        pts = np.asarray(pts)
        return self.R @ np.linalg.svd(pts - pts.mean(axis=0))[2][2]

    def indole_normal(self, t):
        """As MAG-S3c: SVD normal of the nine indole atoms, sign z >= 0, in the FAD frame."""
        pts = np.array([self.atom("TRP", TRP[t], a) for a in INDOLE])
        n = self.R @ np.linalg.svd(pts - pts.mean(axis=0))[2][2]
        return n if n[2] >= 0 else -n

    def centroid(self, t):
        pts = np.array([self.atom("TRP", TRP[t], a) for a in INDOLE])
        return self.R @ (pts.mean(axis=0) - self.o)


def h_dir(x, y, z):
    """Direction of an aromatic X-H bond: the external bisector at X of its ring neighbours Y and Z (PDB frame)."""
    return unit(unit(x - y) + unit(x - z))


def tetra_h(c, a, b):
    """The two tetrahedral C-H directions at c with heavy neighbours a and b (PDB frame)."""
    u1, u2 = unit(a - c), unit(b - c)
    bis, perp = unit(-(u1 + u2)), unit(np.cross(u1, u2))
    ang = np.deg2rad(109.47 / 2)
    return [unit(bis * np.cos(ang) + s * perp * np.sin(ang)) for s in (1, -1)]


def main_axis(t):
    """Axis of the largest |principal value| of the anisotropic part."""
    a = np.asarray(t, float)
    a = a - np.trace(a) / 3 * np.eye(3)
    w, v = np.linalg.eigh(a)
    return v[:, int(np.argmax(np.abs(w)))]


def axis_angle(u, v):
    return float(np.degrees(np.arccos(min(1.0, abs(float(unit(u) @ unit(v)))))))


def kabsch(P, Q):
    H = sum(np.outer(p, q) for p, q in zip(P, Q))
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def wahba(db_axes, targets):
    """Rotation R (db frame -> FAD frame) that best maps the sign-free tensor axes onto the target axes; every sign
    choice is tried and the one with the smallest largest residual is kept. Returns R and the residuals in degrees."""
    keys = list(targets)
    best = None
    for signs in itertools.product((1.0, -1.0), repeat=len(keys)):
        P = [s * db_axes[k] for s, k in zip(signs, keys)]
        Rot = kabsch(P, [targets[k] for k in keys])
        res = {k: axis_angle(Rot @ db_axes[k], targets[k]) for k in keys}
        if best is None or max(res.values()) < max(best[1].values()):
            best = (Rot, res)
    return best


def turn_about(n, deg):
    n = unit(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    a = np.deg2rad(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def choose_c2(rot, normal, db_axes, h_dirs):
    """The fit leaves a turn of 180 degrees about the ring normal free (in-plane axes are sign-free). Keep the rotation
    whose out-of-plane proton axes lie closer to the reconstructed C-H directions; return it, the other one, and the
    angles of both."""
    alt = turn_about(normal, 180.0) @ rot

    def score(r):
        return [min(axis_angle(r @ a, h) for h in h_dirs) for a in db_axes]
    s0, s1 = score(rot), score(alt)
    if max(s1) < max(s0):
        rot, alt, s0, s1 = alt, rot, s1, s0
    return rot, alt, dict(kept_deg=s0, other_deg=s1)


def axial(t, axis):
    w = np.linalg.eigvalsh(np.asarray(t, float))
    i = int(np.argmax(np.abs(w)))
    par, perp = float(w[i]), float(np.mean(np.delete(w, i)))
    a = unit(axis)
    return perp * np.eye(3) + (par - perp) * np.outer(a, a)


def dipolar(r_angstrom):
    r = np.asarray(r_angstrom, float) * 1e-10
    d = MU0 / (4 * np.pi) * G_E * MU_B / np.linalg.norm(r) ** 3 * 1e3
    e = unit(r)
    return d * (np.eye(3) - 3 * np.outer(e, e))


def fib(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    g = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([r * np.cos(g), r * np.sin(g), z])


def ring_grid(n_theta, n_phi):
    """Gauss-Legendre nodes in cos(theta) over the sphere; the upper half (cos > 0) with weights doubled, since the
    yield without CISS is the same at n and -n. Directions ordered ring by ring."""
    x, w = np.polynomial.legendre.leggauss(n_theta)
    keep = x > 0
    x, w = x[keep][::-1], 2 * w[keep][::-1]
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    dirs = [[np.sqrt(1 - c * c) * np.cos(p), np.sqrt(1 - c * c) * np.sin(p), c] for c in x for p in phi]
    return dict(n_theta=int(n_theta), n_phi=int(n_phi), cos_theta=x.tolist(), weights=w.tolist(), dirs=dirs)


def m_shares(values, grid):
    """Shares of the anisotropy by order m about z from yields on the ring grid (mean over the sphere removed)."""
    v = np.asarray(values, float).reshape(len(grid["cos_theta"]), grid["n_phi"])
    w = np.asarray(grid["weights"])
    mean = float(np.sum(w[:, None] * v) / (np.sum(w) * grid["n_phi"]))
    c = np.fft.rfft(v - mean, axis=1) / grid["n_phi"]
    p = np.abs(c) ** 2
    p[:, 1:] *= 2
    if grid["n_phi"] % 2 == 0:
        p[:, -1] /= 2
    e = (w[:, None] * p).sum(axis=0)
    return e / e.sum(), mean, float(v.max() - v.min())


def left_amplitude(shares, sd_deg):
    s = np.deg2rad(sd_deg)
    m = np.arange(len(shares))
    return float(np.sqrt(np.sum(shares * np.exp(-(m * s) ** 2))))


# ---------------------------------------------------------------------------------------------------------------
# Spin system in the radical-split form
# ---------------------------------------------------------------------------------------------------------------
def smat(m):
    s = (m - 1) / 2
    mm = s - np.arange(m)
    sp = np.zeros((m, m), complex)
    for j in range(m - 1):
        sp[j, j + 1] = np.sqrt(s * (s + 1) - mm[j + 1] * (mm[j + 1] + 1))
    sm = sp.conj().T
    return [(sp + sm) / 2, (sp - sm) / 2j, np.diag(mm).astype(complex)]


def embed(mults, ops):
    out = np.ones((1, 1), complex)
    for q, m in enumerate(mults):
        out = np.kron(out, ops.get(q, np.eye(m)))
    return out


def split_nuclei(nitrogens, protons):
    A = [x for x in nitrogens + protons if x["radical"] == "A"]
    B = [x for x in nitrogens + protons if x["radical"] == "B"]
    return A, B


class Radical:
    """Electron (slowest index) and its nuclei: hyperfine part, Zeeman operators, nuclear multiplicities."""

    def __init__(self, nuclei):
        self.mults = [2] + [int(x["mult"]) for x in nuclei]
        self.nn = int(np.prod(self.mults[1:]))
        self.d = 2 * self.nn
        s2 = smat(2)
        self.S = [embed(self.mults, {0: s2[a]}) for a in range(3)]
        self.Hhf = np.zeros((self.d, self.d), complex)
        self.Z = [-GAMMA_E * self.S[a] for a in range(3)]
        for j, x in enumerate(nuclei):
            sn = smat(int(x["mult"]))
            A = np.asarray(x["A"], float)
            for a in range(3):
                self.Z[a] = self.Z[a] - x["gamma"] * embed(self.mults, {j + 1: sn[a]})
                for b in range(3):
                    if A[a, b] != 0.0:
                        self.Hhf += abs(GAMMA_E) * A[a, b] * embed(self.mults, {0: s2[a], j + 1: sn[b]})

    def H(self, n, B0=0.05):
        return self.Hhf + B0 * sum(n[a] * self.Z[a] for a in range(3))


def electron_ops(D):
    """4 x 4 operators on the two electrons (basis index 2*eA + eB): the dipolar term and P_S."""
    s2 = smat(2)
    ED = sum(abs(GAMMA_E) * D[a][b] * np.kron(s2[a], s2[b]) for a in range(3) for b in range(3)) if D is not None \
        else np.zeros((4, 4), complex)
    PS = 0.25 * np.eye(4) - sum(np.kron(s2[a], s2[a]) for a in range(3))
    return ED, PS


def apply_electron(O, M):
    """Electron-only 4 x 4 operator on the matrix form M (dB x dA, rows iB, columns iA, electrons slowest)."""
    dB, dA = M.shape
    hB, hA = dB // 2, dA // 2
    blk = {(a, b): M[b * hB:(b + 1) * hB, a * hA:(a + 1) * hA] for a in (0, 1) for b in (0, 1)}
    out = np.zeros_like(M)
    for a in (0, 1):
        for b in (0, 1):
            acc = out[b * hB:(b + 1) * hB, a * hA:(a + 1) * hA]
            for a2 in (0, 1):
                for b2 in (0, 1):
                    c = O[2 * a + b, 2 * a2 + b2]
                    if c != 0:
                        acc += c * blk[(a2, b2)]
    return out


class Pair:
    def __init__(self, nucA, nucB, D):
        self.A, self.B = Radical(nucA), Radical(nucB)
        self.ED, self.PS4 = electron_ops(D)
        self.Z = self.A.nn * self.B.nn

    # ---- exact dense solver (small rungs) ----
    def full(self, n, B0=0.05):
        dA, dB = self.A.d, self.B.d
        H = np.kron(self.A.H(n, B0), np.eye(dB)) + np.kron(np.eye(dA), self.B.H(n, B0))
        E = self._full_electron(self.ED)
        P = self._full_electron(self.PS4)
        return H + E, P

    def _full_electron(self, O):
        dA, dB = self.A.d, self.B.d
        out = np.zeros((dA * dB, dA * dB), complex)
        IA, IB = np.eye(self.A.nn), np.eye(self.B.nn)
        for i in range(4):
            for j in range(4):
                if O[i, j] != 0:
                    a, b, a2, b2 = i // 2, i % 2, j // 2, j % 2
                    EA = np.zeros((2, 2)); EA[a, a2] = 1
                    EB = np.zeros((2, 2)); EB[b, b2] = 1
                    out += O[i, j] * np.kron(np.kron(EA, IA), np.kron(EB, IB))
        return out

    def exact_yields(self, n, kf, kr, B0=0.05):
        H, P = self.full(n, B0)
        A = 1j * H + 0.5 * kr * P + 0.5 * kf * np.eye(len(H))
        rho0 = P / np.trace(P).real
        X = sla.solve_sylvester(A, A.conj().T, rho0)
        return kf * np.trace(X).real, kr * np.trace(P @ X).real

    # ---- wavefunction propagator (prototype of the Julia code) ----
    def apply(self, M, HA, HB, O):
        return M @ HA.T + HB @ M + apply_electron(O, M)

    def propagate(self, M0, n, kf, kr, B0=0.05, a_delta=40.0, t_end_lifetimes=16.0, exp_mode=False):
        HA, HB = self.A.H(n, B0), self.B.H(n, B0)
        O = self.ED - 0.5j * kr * self.PS4
        lo = np.linalg.eigvalsh(HA)[0] + np.linalg.eigvalsh(HB)[0] + np.linalg.eigvalsh(self.ED)[0]
        hi = np.linalg.eigvalsh(HA)[-1] + np.linalg.eigvalsh(HB)[-1] + np.linalg.eigvalsh(self.ED)[-1]
        a = 0.5 * (hi - lo) * 1.001 + 1.0
        b = 0.5 * (hi + lo)
        dt = a_delta / a
        K = int(np.ceil(a_delta + 10 * a_delta ** (1 / 3) + 20))
        Q = int(np.ceil(0.6 * a_delta)) + 12
        xq, wq = np.polynomial.legendre.leggauss(Q)
        sq, wq = 0.5 * dt * (xq + 1), 0.5 * dt * wq
        k = np.arange(K + 1)
        pref = np.where(k == 0, 1.0, 2.0) * (-1j) ** k
        Cq = pref[:, None] * jv(k[:, None], a * sq[None, :]) * np.exp(-1j * b * sq)[None, :]
        Cend = pref * jv(k, a * dt) * np.exp(-1j * b * dt)
        n_steps = int(np.ceil(t_end_lifetimes / kf / dt))
        Oc = O - b * np.eye(4)
        apply_t = lambda X: (self.apply(X, HA, HB, Oc)) / a           # noqa: E731  (H' - b) / a, b on the electron block
        M = M0.copy()
        phiF = phiR = phiS = 0.0
        t0 = 0.0
        for _ in range(n_steps):
            T = [M, apply_t(M)]
            for _k in range(2, K + 1):
                T.append(2 * apply_t(T[-1]) - T[-2])
            Tm = np.stack([t.reshape(-1) for t in T], axis=1)
            Psi = Tm @ Cq
            for q in range(Q):
                v = Psi[:, q].reshape(M.shape)
                w = wq[q] * np.exp(-kf * (t0 + sq[q]))
                nrm = float(np.vdot(v, v).real)
                ps = float(np.vdot(v, apply_electron(self.PS4, v)).real)
                phiF += kf * w * nrm
                phiR += kr * w * ps
                phiS += kf * w * ps
            M = (Tm @ Cend).reshape(M.shape)
            t0 += dt
        # population left at t0, split between the channels by the instantaneous singlet fraction
        rem = np.exp(-kf * t0) * float(np.vdot(M, M).real)
        s = float(np.vdot(M, apply_electron(self.PS4, M)).real) / max(float(np.vdot(M, M).real), 1e-300)
        phiF += rem * kf / (kf + kr * s)
        phiR += rem * kr * s / (kf + kr * s)
        return phiF, phiR, phiS

    def singlet_state(self, nucA_vec, nucB_vec):
        a_up = np.concatenate([nucA_vec, np.zeros_like(nucA_vec)])
        a_dn = np.concatenate([np.zeros_like(nucA_vec), nucA_vec])
        b_up = np.concatenate([nucB_vec, np.zeros_like(nucB_vec)])
        b_dn = np.concatenate([np.zeros_like(nucB_vec), nucB_vec])
        return (np.outer(b_dn, a_up) - np.outer(b_up, a_dn)) / np.sqrt(2)


def coherent(mult, theta, phi):
    two_i = mult - 1
    j = np.arange(mult)
    c = np.sqrt([comb(two_i, int(x)) for x in j]) * np.cos(theta / 2) ** (two_i - j) * np.sin(theta / 2) ** j
    return c * np.exp(1j * j * phi)


def product_state(vecs):
    out = np.ones(1, complex)
    for v in vecs:
        out = np.kron(out, v)
    return out
