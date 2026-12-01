# MAG-S2c: real radical pairs W_C and W_D with many nuclei and the electron dipole

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24722612.svg)](https://doi.org/10.5281/zenodo.24722612)

A pre-registered simulation study of how much of the magnetic anisotropy of the cryptochrome 4a radical pairs FAD-W_C and FAD-W_D survives in-plane disorder of the receptor, once the electron-electron dipolar coupling and up to 11 protons are included, and whether that answer has converged with the number of nuclei.

Author: Julia Ryzhkova (Siriona, siriona.one; ORCID 0009-0005-4194-6059).
Status: protocol v0.3, frozen on 29 November 2026 (SHA-256 posted in https://t.me/attractordm/82, see FREEZE.txt); run done on the author's laptop from 29 November 13:59 to 1 December 2026 19:44 (laptop time, UTC+5), all 43 jobs; results below. Published as part of release v0.4.0 of this repository (1 December 2026), archived on Zenodo as https://doi.org/10.5281/zenodo.24722612.

## The question

MAG-S3f computed the real pairs with three nuclei (N5, N10, N1): full in-plane disorder left 56% of the amplitude in W_C and 13% in W_D. The p9 pattern (nine protons, no dipolar coupling) showed that protons move anisotropy out of order m = 0. MAG-S2c adds both at once.

Model: radical-pair spin Hamiltonian with RadicalPy 1.0.9 hyperfine tensors rotated into the 6PU0 structure, Haberkorn kinetics, B0 = 50 uT. Ladder of whole proton groups: P0 (N5, N10, N1 only, exact), P3 (+ Trp Hb1, H1, H4, exact), P6 (+ FAD C8 methyl), P9 (+ FAD H24, H29, H30), P11 (+ Trp H7, H2; Hilbert space 221,184). P6-P11 use Haar-random nuclear states and Chebyshev propagation. Cells: C-cry4a (W_C, kF = 5e6, kR = 3.4e5 s^-1), C-own (W_C, kR = 1.2e7 s^-1), D-cry4a (W_D, kR = 3.4e5 s^-1). The yield over field directions is split into azimuthal orders m about the receptor axis; in-plane jitter sigma leaves sqrt(sum_m share_m exp(-m^2 sigma^2)) of the amplitude.

- **H1.** W_C (C-cry4a) at P11 keeps at most 0.56 of the amplitude at full disorder (360 degrees).
- **H2.** W_D (D-cry4a) at P11 keeps at most 0.20.
- **H3.** The picture has converged: in each cell the share of m = 0 and the amplitude left at 360 degrees differ by at most 0.05 between P9 and P11. If H3 fails, H1 and H2 are read as preliminary.

## Contents

| Path | What it is |
|---|---|
| `protocol/MAG-S2c_protocol_v0.3_ru.md` | frozen protocol, in Russian |
| `protocol/MAG-S2c_protocol_v0.3_with_results_ru.md` | the frozen protocol with the results and the analyses after the run |
| `protocol/MAG-S2c_plan_v0.1_ru.md`, `..._v0.1_ru.md`, `..._v0.2_ru.md` | earlier design versions |
| `FREEZE.txt`, `SHA256SUMS_freeze.txt` | the freeze and its hashes |
| `RUN_RECORD.txt` | log of the run written after the freeze (screen photos, times, rule I3 per job, analysis) |
| `prerun_logs/` | checks I0-I5 and pilot timing on the frozen code |
| `code/mag_s2c.jl` | Julia code: modes check, pilot, run, status |
| `code/make_inputs.py`, `code/s2c_ref.py`, `code/mag_s2c_inputs.json` | builder and Python reference of the inputs (rotations, nuclei, dipolar tensors, grids, checks) |
| `code/analyze_s2c.py` | frozen analysis: m-shares with noise correction, jackknife, H1-H3, I6 |
| `code/setup.jl`, `code/env/` | package setup and the exact Julia environment |
| `results/run_v03/out/` | the 43 CSV files of yields per direction and sample, checks.log, pilot.log, rule_I3.log |
| `results/run_v03/results.json`, `analyze.log` | output of the frozen analysis |

## Reproduce

```
cd code
julia setup.jl
julia --project=. -t 4 mag_s2c.jl check out
julia --project=. -t 4 mag_s2c.jl run out          # resumes where it stopped
python3 -I analyze_s2c.py mag_s2c_inputs.json out results.json
```

## Results

Valid run: checks I0-I5 passed before the run, I6 passed (largest grid difference 8.5e-7, tolerance 0.01).

| Hypothesis | Result | Verdict |
|---|---|---|
| H1 | W_C at P11: 0.468 (jackknife SE 0.089) | met |
| H2 | W_D at P11: about 0 (M = 2; 0.12 without the noise correction) | met |
| H3 | P9 vs P11: C-cry4a 0.050 / 0.057, C-own 0.030 / 0.020, D-cry4a 0.559 / 0.747 | not met |

By the protocol rule H1 and H2 are therefore preliminary, and the P11 patterns are not final for MAG-S3g.

Exploratory results:
- **E1.** The anisotropy range falls about 50 times from P0 to P11 in each of the three cells with the dipole (W_C Cry4a 3.5e-4 to 7.2e-6). Fast recombination gives a 9 times larger range at P11.
- **E2.** The dipolar coupling lowers the range 1.2-11 times. In W_D it removes almost all of m = 0 at P0, P3 and P11 (without it W_D at P11 would keep 0.76).
- **E3.** No sharp spike: the share of m = 5 is at most 1.4e-4.
- **E5.** The second rotation of the flavin (P9) does not change the picture within the noise.

## Analyses after the run (1 December 2026, outside the frozen design)

None of these was written down before the run, so they do not change the verdicts. The full account, in Russian, is the section «Разборы после прогона» of the protocol with results.

- **Precision vs tolerance.** The jackknife SE of the shares is 0.12-0.28 at P9 and 0.06-0.09 at P11, larger than the 0.05 tolerance of H3. In C-cry4a the miss (0.007) is far below the noise. Convergence tolerances should be set together with the error and M planned for them.
- **Loudness converges, shape does not.** The range falls smoothly, while the m-shares jump between rungs, already between the exact P0 and P3. Adding Trp H7 and H2 moves the m = 0 share without the dipole from 0.52 to 0.10 in W_C and from 0.24 to 0.58 in W_D, beyond the noise. The shape of the response at 14 nuclei has not converged; tensor-network methods (Hino et al. 2025, arXiv:2509.22104) are the next check.
- **W_D at P9.** With the dipole, W_D keeps 0.13, 0.11 and 0.00 at P0, P3 and P11, but 0.75 (SE 0.18) at P9. This run cannot tell a real reshaping from noise missed by an 8-sample jackknife.
- **Noise-dominated cells.** P6 C-own and P6 D-cry4a with the dipole have noise power above the signal; their m-shares are not interpreted.
