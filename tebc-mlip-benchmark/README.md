# MACE benchmark for β-RE₂Si₂O₇

How well does the MACE-MP-0 machine-learned potential reproduce the crystal
structure of the β-disilicate EBC materials (C2/m, thortveitite type) for
Sc, Y, Er, Lu and Yb? The CMAS screen in [`../ebc-re-analysis`](../ebc-re-analysis)
relies on MACE, so this is a direct check of where it can be trusted.

## Method
* Input: one 22-atom conventional cell per compound from Materials Project
  (`*.cif`).
* [`relax_compositions.py`](relax_compositions.py): full cell and ion
  relaxation with MACE (BFGS, fmax 0.01 eV/Å). Results are in
  [`results/`](results/) (`relaxation_results_medium.json`: all five
  compounds; `relaxation_results_small.json`: Y, Yb, Lu with the small model).
* [`compare_reference.py`](compare_reference.py), run on GitHub Actions
  ([`mlip-benchmark.yml`](../.github/workflows/mlip-benchmark.yml)),
  compares the relaxed cells with three references:
  * the Materials Project input structures;
  * our own DFT-PBE relaxations (Quantum ESPRESSO, 4f in core for Lu and
    Yb) from the DFT check in `ebc-re-analysis` (Sc, Y, Lu, Yb);
  * experiment (cell parameters from the comparison table of a 2024
    J. Adv. Ceram. paper, a secondary source; no retrievable value was
    found for β-Y₂Si₂O₇).

## Results
Volume per formula unit, MACE-MP-0 (medium):

| | Sc | Y | Er | Lu | Yb |
|---|---|---|---|---|---|
| MACE vs our DFT-PBE | +0.6 % | +1.0 % | n/a | +1.1 % | **+9.1 %** |
| MACE vs experiment | +3.0 % | n/a | +1.9 % | +0.8 % | **+9.9 %** |
| our DFT-PBE vs experiment | +2.4 % | n/a | n/a | −0.4 % | +0.7 % |
| MACE *b* / *c* axis vs experiment | +1.0 / +1.5 % | n/a | +0.6 / +1.2 % | +0.3 / +0.9 % | **+3.2 / +4.8 %** |

* For Sc, Er, Lu (and Y, against the MP structure) MACE behaves like a
  typical GGA-trained potential: cells a few percent too large, with the
  shape preserved.
* **Yb fails.** The cell is about 10 % too large, and the distortion is
  anisotropic. The small model is no better. Er (4f¹¹) behaves normally, so
  the problem is specific to Yb. The likely cause is the Yb²⁺/Yb³⁺ valence
  ambiguity in the training data: Materials Project retired its GGA Yb
  calculations. The same failure shows up in the CMAS screen as overbinding
  of every Yb phase by 20–140 meV/atom, which is why the screen does not
  use MACE for Yb.
* **The error is MACE's, not DFT's.** Our own PBE relaxation with the 4f
  shell frozen in the core gets β-Yb₂Si₂O₇ within 0.7 % of experiment, while
  MACE is 9 % larger than that DFT cell. For the other rare earths MACE is
  within about 1 % of our DFT.

Full table: [`results/benchmark_comparison.md`](results/benchmark_comparison.md).

## Caveats
* The JSON files label the MP input structures "DFT-PBE", but the Lu, Sc
  and Yb CIFs are 2–3 % smaller than MP's PBE structures and match MP's
  default structures instead (probably r2SCAN-relaxed). They are called
  "MP input" in the comparison.
* Commit 55b1ce7 describes the five-compound run as MACE-MPA-0. The stored
  results are labelled MACE-MP-0 medium, and the comparison uses that label.
* The experimental cell parameters come from a secondary compilation and
  should be checked against the original crystallographic papers.
