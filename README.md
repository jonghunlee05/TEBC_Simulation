# TEBC Simulation

[![Multi-scale modelling CI](https://github.com/jonghunlee05/TEBC_Simulation/actions/workflows/multiscale-ci.yml/badge.svg)](https://github.com/jonghunlee05/TEBC_Simulation/actions/workflows/multiscale-ci.yml)
[![MLIP benchmark](https://github.com/jonghunlee05/TEBC_Simulation/actions/workflows/mlip-benchmark.yml/badge.svg)](https://github.com/jonghunlee05/TEBC_Simulation/actions/workflows/mlip-benchmark.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Computational materials work on **rare-earth silicate thermal and
environmental barrier coatings (T/EBCs)**. These coatings protect SiC/SiC
ceramic-matrix composites in the hot sections of gas turbines. Their main
failure mode in service is attack by molten CMAS
(calcium–magnesium–alumino-silicate deposits from ingested sand and ash).

## Main result

A screen of 95 rare-earth silicates, combining Materials Project data, a
machine-learned interatomic potential (MACE-MP-0), molecular dynamics and
targeted DFT, finds that **β-Sc₂Si₂O₇ resists CMAS-driven apatite formation
better than β-Yb₂Si₂O₇**, the current standard EBC. Its thermal expansion
stays within the uncertainty of the other low-expansion disilicates. The
ranking reproduces the experimental rare-earth trend, and an independent
DFT calculation confirms the key reaction energies to within 2.5 meV/atom.

<p align="center">
  <img src="ebc-re-analysis/output/pareto_reactivity_vs_cte.png" width="620"
       alt="CMAS reactivity against thermal-expansion mismatch for 95 rare-earth silicates">
</p>

→ **Method, validation and results: [`ebc-re-analysis/`](ebc-re-analysis/)**

## Contents

| Folder | What it is |
|---|---|
| [`ebc-re-analysis/`](ebc-re-analysis/) | **CMAS screen.** Phase diagrams for 16 rare earths, with the missing reaction products filled in by MACE. Apatite driving force, thermal expansion from MD, Pareto ranking against the Yb₂Si₂O₇ baseline, a CMAS composition sweep and a DFT (Quantum ESPRESSO) check. |
| [`tebc-mlip-benchmark/`](tebc-mlip-benchmark/) | **MLIP benchmark.** MACE-MP-0 relaxations of β-RE₂Si₂O₇ (Sc, Y, Er, Lu, Yb) against Materials Project, our own DFT and experiment. MACE is within about 1 % for Sc, Y and Lu, but its Yb cell is 9 % too large; DFT with the 4f shell in the core gets Yb within 0.7 %. |
| [`tebc-multi-scale-modelling/`](tebc-multi-scale-modelling/) | **Multi-scale framework.** A Python package linking atomistic, MD, mesoscale and continuum models of a full T/EBC stack, with tests on CI. The current pipeline chains literature data and closed-form models; see its [`KNOWN_LIMITATIONS.md`](tebc-multi-scale-modelling/KNOWN_LIMITATIONS.md). |

## How the computation runs

All heavy calculations run on free GitHub-hosted runners, through the
workflows in [`.github/workflows/`](.github/workflows/):

* MACE relaxations and elastic tensors;
* about 50 molecular-dynamics jobs;
* Quantum ESPRESSO relaxations of 42-atom cells.

Long calculations are split into jobs under the 6-hour runner limit and
resume from saved state, and every number in the READMEs comes from a CI
run whose outputs are committed in the repository.

| Workflow | Purpose |
|---|---|
| [`ebc-screening.yml`](.github/workflows/ebc-screening.yml) | CMAS screen: Materials Project data, MACE, optional MD, ranking, validation |
| [`ebc-dft.yml`](.github/workflows/ebc-dft.yml) | DFT check of the apatite reaction (Quantum ESPRESSO, resumable) |
| [`mlip-benchmark.yml`](.github/workflows/mlip-benchmark.yml) | MACE vs DFT vs experiment for β-RE₂Si₂O₇ |
| [`multiscale-ci.yml`](.github/workflows/multiscale-ci.yml) | tests and lint for the multi-scale framework |

## Tools and data

* [Materials Project](https://materialsproject.org) (via `mp-api`, `pymatgen`)
* [MACE-MP-0](https://github.com/ACEsuit/mace) machine-learned interatomic potential, [ASE](https://wiki.fysik.dtu.dk/ase/)
* [Quantum ESPRESSO](https://www.quantum-espresso.org) with [PseudoDojo](http://www.pseudo-dojo.org) pseudopotentials
* Experimental thermal-expansion and CMAS-trend data, cited in
  [`ebc-re-analysis/literature/`](ebc-re-analysis/literature/)

## Citing and licence

To cite this work, use GitHub's "Cite this repository" button
([`CITATION.cff`](CITATION.cff)). The code and data are released under the
[MIT licence](LICENSE).

## Author

Jonghun Lee
