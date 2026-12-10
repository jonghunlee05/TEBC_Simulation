# TEBC Simulation

Computational work on rare-earth silicate thermal and environmental barrier
coatings (T/EBCs) for SiC/SiC ceramic-matrix composites in gas-turbine hot
sections. The repository has three parts:

| Folder | What it is | Status |
|---|---|---|
| [`ebc-re-analysis/`](ebc-re-analysis/) | CMAS-resistance screen of 95 RE silicates against the β-Yb₂Si₂O₇ baseline, from Materials Project data and the MACE-MP-0 potential, run on GitHub Actions | Done. Ranking validated against literature; CTE from MACE MD (0.4 ×10⁻⁶ K⁻¹ RMSE vs literature); Pareto shortlist and CMAS composition sweep; DFT (Quantum ESPRESSO on GitHub Actions) confirms Sc₂Si₂O₇ ahead of the Yb₂Si₂O₇ baseline by 29 meV/atom |
| [`tebc-mlip-benchmark/`](tebc-mlip-benchmark/) | MACE-MP-0 relaxations of β-RE₂Si₂O₇ (Sc, Y, Er, Yb, Lu) against Materials Project, our DFT and experiment | Done: MACE within about 1 % of our DFT for Sc, Y, Lu; fails for Yb (+9 % volume), which our DFT gets within 0.7 % of experiment |
| [`tebc-multi-scale-modelling/`](tebc-multi-scale-modelling/) | Python framework linking atomistic, MD, mesoscale and continuum models of a T/EBC stack | Framework and tests in place, tests run on CI; the pipeline currently chains database lookups and closed-form models (see its `KNOWN_LIMITATIONS.md`) |

Start with [`ebc-re-analysis/README.md`](ebc-re-analysis/README.md) for the
method, the validation and the current results of the screen.
