# MAG-S3f: order of the molecules in the retina, shape of the code and precision of the compass

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24722612.svg)](https://doi.org/10.5281/zenodo.24722612)

A pre-registered simulation study of whether in-plane disorder of the cryptochrome molecules brings back the RP² shape of the radical-pair compass code that the nine-proton pattern lost in MAG-S3e, and what the order does to the precision with which the field direction can be read from the code.

Author: Julia Ryzhkova (Siriona, siriona.one; ORCID 0009-0005-4194-6059).
Status: protocol v0.3, frozen on 26 November 2026 (SHA-256 posted in https://t.me/attractordm/81, see FREEZE.txt); confirmatory run done on 26 November 2026, results below. Published as part of release v0.4.0 of this repository (1 December 2026), archived on Zenodo as https://doi.org/10.5281/zenodo.24722612.

## The question

In the MAG-S2 retina the molecular z axis lies along the receptor axis and the in-plane x axis is turned from the local meridian by sigma times a standard normal draw, sigma = 10 degrees. The quadratic tensor of p9q is rhombic, so with this order two of the five quadratic directions of the code nearly collapse. MAG-S3f keeps every draw of the bird and changes only sigma: 10, 20, 30, 40, 50, 60 and 360 degrees.

1. **H1.** Does the p9 compass get the RP² label in at least 160 of 200 birds at 360 degrees, and more often than at 10 degrees on the same birds?
2. **H2.** Does the share of variance in principal components 4 and 5 of the noiseless code predict the RP² label over the seven levels (AUC at least 0.75, bootstrap lower bound above 0.5)?
3. **H3.** Does the median axial error of a nearest-template decoder differ between 10 and 360 degrees (two-sided Wilcoxon)?

The levels of one pattern share the noise streams of the frozen recording (common random numbers): two records of a bird differ only in its retina.

## Contents

| Path | What it is |
|---|---|
| `protocol/MAG-S3f_protocol_v0.3_ru.md` | protocol, in Russian |
| `protocol/MAG-S3f_protocol_v0.3_with_results_ru.md` | the frozen protocol with the section of results and the analyses after the run |
| `results/confirmatory_run_v03/` | archive of the 5000 records, results.json, analyze.log, confirmatory.log |
| `results/posthoc/` | analyses after the run, outside the frozen design: thresholds of the Klein labels, azimuthal orders m, CISS polarity (scripts and outputs) |
| `FREEZE.txt`, `SHA256SUMS_freeze.txt` | the freeze: posted SHA-256, times of the run |
| `protocol/MAG-S3f_protocol_v0.2_ru.md` | the design version approved by the author |
| `code/mag_s3f.py` | the bird with a given jitter, the 25 cells, decoder, code dimension, invariants I6 and I7; modes physics, smoke, run |
| `code/make_delta.py`, `code/depth_p9.json` | constants of the realistic modulation depth (trial birds 9601-9620) |
| `code/analyze_s3f.py` | frozen analysis: invariants I1-I7, atlas gate, Q1-Q3, H1-H3, S1-S4, E1-E5 |
| `code/test_s3f.py` | tests that need no ripser |
| `code/mag_s3e.py`, `make_p9.py`, `physics_p9.json`, `data/`, `mag_s3_stage2_bird101.json` | frozen files of MAG-S3e v0.3 |
| `code/mag_s3.py`, `mag_s2.py`, `physics.json`, `mag_s2_bird1.json`, `requirements.txt` | frozen files of MAG-S3 v0.1.0 |
| `code/scripts/pipeline.sh` | driver: smoke (bird 9511), blind (birds 9451-9452, output deleted) and confirmatory (birds 501-700) |
| `code/scripts/make_colab_notebook.py` | builds the Colab notebook with the files and their SHA-256 inside |
| `notebooks/MAG-S3f_colab.ipynb` | Colab notebook: checks, blind check, confirmatory run, report |

## Reproduce

```
cd code
python3 -I make_delta.py --check               # depth_p9.json (about an hour on one core)
python3 -I test_s3f.py                         # tests
python3 -I mag_s3f.py physics --out OUT        # I4, I6, I7
bash scripts/pipeline.sh smoke OUT_PARENT      # tests, physics, smoke check with topology (needs ripser)
bash scripts/pipeline.sh blind OUT_PARENT 1    # 25 cells on birds 9451-9452, technical facts only
bash scripts/pipeline.sh confirmatory OUT_PARENT 0.5   # birds 501-700; rerun while it exits with 3
```

## Results (birds 501-700)

Valid run: invariants I1-I7 ok (I1 by tolerance on a 24-processor Haswell runtime, I3 bitwise), atlas gate open (RP2 196, sphere 200 of 200), Q1-Q3 met.

| Hypothesis | Result | Verdict |
|---|---|---|
| H1 | p9 at 360 degrees: RP2 in 138 of 200 (need 160); at 10 degrees in 0; discordant pairs 138 and 0, p = 3e-42 | not met |
| H2 | AUC 0.876, 95% interval over birds 0.859-0.893 | met |
| H3 | median axial error of p9 5.42 degrees at 10, 4.77 at 360; higher at 10 in all 200 birds, p = 1.4e-34 | met, error higher with order |

RP2 of the compass (of 200) by jitter 10/20/30/40/50/60/360 degrees: p9 0/0/2/82/143/139/138, p9q 2/30/133/144/153/170/160, MAG-S2 172/177/172/182/164/177/175. Without RP2 the disordered p9 birds are mostly labelled Klein (45 at 360 degrees). Exploratory cells with the realistic loss of modulation depth: RP2 in 187 birds at 60 and 182 at 360 degrees, median error 7.7 and 8.2 degrees. The full account is in the protocol with results.

## Analyses after the run (29 November 2026, outside the frozen design)

None of these was written down before the run, so they do not change the verdicts of H1-H3. Scripts and outputs are in `results/posthoc`; the full account, in Russian, is the section «Разборы после прогона» of the protocol with results.

- **Klein labels and thresholds.** In the control cells a Klein label is RP2 plus one weak free loop: the second Z2 bar is a median 0.42 of the longest against the threshold 0.40, and in 77-87% of these records the same loop is also present over Z3. In p9 the second loop is longer (median 0.48 at 360 degrees, 0.59 at 40). Over 15 settings of the rule (rel 0.35-0.55, null 3-5) p9 at 10 degrees never gets RP2 and no control cell gets a false RP2, while the RP2 count of p9 at 360 degrees ranges from 16 to 192. The contrast of order and disorder is robust; the count itself is too fragile for a decision by a single threshold.
- **Azimuthal orders.** In-plane jitter with SD sigma multiplies order m about the receptor axis by exp(-m^2 sigma^2 / 2). For p9 the square root of the surviving power, 0.73, 0.66 and 0.61 at 40, 60 and 360 degrees, matches the measured loss of signal, 0.747, 0.671 and 0.622. The share of m = 0 is 0.95 in the MAG-S2 pair, 0.37 in p9 (nine protons, no dipolar coupling), 0.31 in W_C and 0.02 in W_D, and 0.90-0.94 in W_C and W_D without the dipolar coupling. Full disorder would leave 13% of the amplitude in W_D and 56% in W_C (three nuclei).
- **CISS polarity.** In the 574 CISS cells of MAG-S3c the yield was split into its even (axial) and odd (polarity) parts. In the simple pair disorder erases the polarity (form K on x: ratio 0.26 to 0.03). In the real pairs the odd part of forms K and E along the pair axis is mostly m = 0, so disorder raises the ratio: W_C 0.21 to 0.42, W_D 0.41 to 1.26. The robin compass is an inclination compass, blind to polarity (Wiltschko & Wiltschko 1972), so at the CISS strength of the run this favours order. Form P-same gives polarity above the axial signal even with order; form P-LH gives little polarity either way. The CISS strength of the cells is generous: Denton et al. (2026) find an anisotropy about ten times lower.
