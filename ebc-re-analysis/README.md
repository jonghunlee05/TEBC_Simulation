# CMAS screening of rare-earth silicate EBCs

Which rare-earth (RE) silicates resist attack by molten CMAS
(calcium-magnesium-alumino-silicate deposits) better than the standard
environmental barrier coating, β-Yb₂Si₂O₇, while keeping a thermal-expansion
match to the SiC/SiC substrate?

This folder is a computational screen. It uses Materials Project (MP) DFT
data, the MACE-MP-0 machine-learned potential, and literature data for
validation. Everything heavy runs on GitHub Actions
([`.github/workflows/ebc-screening.yml`](../.github/workflows/ebc-screening.yml)).

![Pipeline](ebc_research_pipeline_v3.svg)

Status of the stages in the diagram:

| Stage | Status |
|---|---|
| Candidate set, phase reference, CMAS proxies, phase diagrams | done |
| Reaction energy and products | done (apatite driving force + interfacial reactions) |
| Gibbs at 1300 °C | tried; kept as a diagnostic only (see below) |
| CTE + modulus | done (MACE elastic tensors; CTE from MACE molecular dynamics) |
| Validate against literature | done: CMAS trend reproduced |
| Pareto scoring, Pareto plot, ranking with uncertainty | done |
| CMAS composition sweep | done |
| Targeted DFT check | done: DFT reproduces the screen to within 2.5 meV/atom for Sc, Lu, Yb (see section 7) |
| Protectiveness, mechanism map | out of scope: they need melt and kinetics models that this framework does not have |

## Method

### 1. Candidates and phase diagrams
* 95 RE–Si–O compounds (16 rare earths) from MP, listed in
  [`rare_earth_silicates.csv`](rare_earth_silicates.csv).
* For each rare earth, a phase diagram of the {RE, Si, O, Ca, Mg, Al} system
  from MP GGA/GGA+U entries.

### 2. Two gaps in the MP data, and how they are filled
These gaps decided the earlier version of the ranking, so they are worth stating.

* **Yb has no GGA data in MP.** MP retired its Yb GGA calculations, so Yb
  compounds exist only as r2SCAN calculations. Before this fix, the Yb phase
  diagram had no Yb compounds at all. Yb is now rebuilt on the GGA scale:
  Yb₂O₃ is anchored to its r2SCAN formation energy, and Yb₂Si₂O₇ uses its
  r2SCAN formation-from-oxides energy shifted by the mean GGA − r2SCAN offset
  of the same reaction for Lu, Tm and Er (+17.1 ± 0.4 meV/atom).
* **The apatite is missing.** The main CMAS reaction product, the oxyapatite
  Ca₂RE₈(SiO₄)₆O₂, is in MP only for La and Ce, so other rare earths could not
  form it. Missing key phases (apatite, X2 monosilicate, garnet, perovskite)
  are built by prototype substitution, relaxed with MACE-MP-0 and placed on
  the MP energy scale through their MACE energy of formation from the binary
  oxides ([`phase_patch.py`](phase_patch.py)).
  * MACE error on the 56 phases MP already has: **7.8 meV/atom RMSE**.
  * MACE is **not** used for Yb. It overbinds every Yb phase by 20–140
    meV/atom against the trend of the neighbouring rare earths, probably
    because it was trained on MP's retired Yb data. Yb phases come instead
    from a quadratic fit of formation energy against RE³⁺ radius (scatter
    4–11 meV/atom). For Yb₂Si₂O₇, the fit agrees with the r2SCAN-based value
    to within 2.5 meV/atom.

### 3. Reactivity
* **Apatite driving force (primary).**
  x RE silicate + 2 CaSiO₃ (± SiO₂) → Ca₂RE₈(SiO₄)₆O₂ (± SiO₂),
  in eV per atom of reactants, at 0 K. CaSiO₃ stands in for the Ca-silicate
  melt. More negative means more prone to apatite formation. This measure was
  chosen because apatite formation is the degradation mechanism reported in
  experiments.
* **Interfacial worst case (secondary).** pymatgen `InterfacialReactivity`
  against CaO, anorthite, MgO and a model CMAS composition, taking the most
  negative energy over the four. In practice CaO sets it through
  CaO + SiO₂ → Ca₂SiO₄, which barely depends on the rare earth. It is
  reported but not used for ranking.
* **Uncertainty.** Every patched phase carries its own σ (MACE RMSE, or the
  fit/anchor σ for Yb). The screen is repeated with patched energies shifted
  by ±σ to give lower and upper bounds.
* **1300 °C.** A 1573 K screen with the Bartel et al. (2018) Gibbs-energy
  descriptor is kept only as a diagnostic. The descriptor's error (~50–60
  meV/atom) is as large as the reaction energies being compared, and at
  1573 K it predicts that RE disilicates decompose into their oxides, which
  experiments contradict.

### 4. Elastic moduli and thermal expansion
* Elastic tensors from MACE by finite strain (±0.5 %, ions relaxed). Against
  MP DFT tensors (6 compounds): bulk modulus error 4.3 %, shear 6.2 %.
* A Debye–Grüneisen CTE estimate from the moduli was tried. It does not
  reproduce the literature (leave-one-out error 2.4 ×10⁻⁶ K⁻¹; it cannot
  separate disilicates, about 4, from monosilicates, 7–8), so it is used only
  as a last resort.
* **CTE from MACE molecular dynamics** ([`mlip/mace_md_cte.py`](mlip/mace_md_cte.py)).
  For 29 structures (Yb excluded, see above), NPT MD at 300 K and 1573 K
  (supercells up to 220 atoms, 2 ps equilibration, 4 ps production) gives
  the mean linear CTE ((V₁₅₇₃/V₃₀₀)^⅓ − 1)/1273 K, with no fitting to experiment.

  | Compound | Literature | MACE MD | Error |
  |---|---|---|---|
  | β-Er₂Si₂O₇ | 4.1 ± 0.8 | 4.43 ± 0.08 | +0.33 |
  | β-Y₂Si₂O₇ | 4.65 ± 0.8 | 4.46 ± 0.15 | −0.19 |
  | β-Lu₂Si₂O₇ | 4.8 ± 0.8 | 4.72 ± 0.11 | −0.08 |
  | β-Sc₂Si₂O₇ | 5.4 ± 0.7 | 5.75 ± 0.10 | +0.35 |
  | X2-Y₂SiO₅ | 8.36 ± 0.5 | 7.65 ± 0.10 | −0.71 |

  (×10⁻⁶ K⁻¹; MD ± is the statistical error of the MD volumes.) RMSE
  0.39 ×10⁻⁶ K⁻¹, inside the scatter of the measurements themselves, against
  2.4 for the Debye–Grüneisen model. MD keeps the β-disilicates (C2/m,
  4.4–5.8) apart from the monosilicates and the other disilicate polymorphs
  (6.9–10.2). Full table: [`output/md_cte_vs_literature.csv`](output/md_cte_vs_literature.csv).
* **Literature values** ([`literature/cte_literature.csv`](literature/cte_literature.csv))
  were checked against sources. The β-disilicates use the dilatometry
  measurements of Toher et al. (arXiv:2303.02540, Table 2) together with the
  literature value cited there. Measurements of the same compound differ by
  up to 1.3 ×10⁻⁶ K⁻¹ (Yb₂Si₂O₇: 4.0 and 4.9), so each anchor carries an
  uncertainty of 0.45–0.8. No polycrystalline Lu₂SiO₅ value was found, so
  Lu₂SiO₅ uses MD.
* For the ranking, the CTE source is the literature value where one exists, otherwise
  MACE MD (σ = its RMSE above), and the model only as a last resort.

### 5. Validation
Experiments report that larger RE cations form apatite more readily, so
reactivity should rise with RE³⁺ radius: Gd > Y ≥ Er > Yb ≥ Lu
([`literature/cmas_trend_literature.md`](literature/cmas_trend_literature.md)).
The test is the Spearman correlation between reactivity and Shannon radius
within each family. A pass requires ρ ≤ −0.5, with Yb and Lu in the
less-reactive half.

| Measure | RE₂Si₂O₇ | RE₂SiO₅ |
|---|---|---|
| Earlier version (0 K, unpatched) | ρ = +0.44, fail | ρ = +0.73, fail |
| Interfacial worst case, 0 K | ρ = +0.33, fail | ρ = +0.75, fail |
| **Apatite driving force, 0 K** | **ρ = −0.76, pass** | **ρ = −0.92, pass** |
| Apatite driving force, lower / upper bound | pass / pass | pass / pass |

Full report: [`output/validation_report.md`](output/validation_report.md).

### 6. CMAS composition sweep
[`cmas_composition_sweep.py`](cmas_composition_sweep.py) recomputes the
apatite driving force against 11 melt compositions instead of CaSiO₃: a
Ca–Si series from CaSi₃O₇ to Ca₂SiO₄, and the model CMAS glass
(33 CaO : 9 MgO : 13 AlO₁.₅ : 45 SiO₂, mol%) with Ca-rich, Si-rich, Al-rich
and Mg-rich variants. The melt and the leftover oxides are taken as their
most stable crystalline assemblage.

* With CaSiO₃ it reproduces the main screen exactly.
* **Within a family the result cannot depend on the melt.** All RE₂Si₂O₇
  compounds share the same reaction stoichiometry for a given melt, so the
  melt terms are identical and only the per-atom scale changes. The trend
  check, and Sc₂Si₂O₇ ahead of Yb₂Si₂O₇ (by 23–32 meV/atom, beyond the
  bounds), therefore hold in all 11 melts by construction, not as an
  independent confirmation.
* **Between families the melt matters.** Ca-rich melts favour the
  monosilicates: for Ca₂SiO₄, Lu₂SiO₅ moves above Lu₂Si₂O₇ and Y₂SiO₅ rises
  from +0.012 to +0.032 eV/atom (rank correlation with the CaSiO₃ ranking
  falls to τ = 0.60). This does not change the shortlist, because the
  monosilicates are ruled out on thermal expansion.
* So the remaining uncertainty in the Sc₂Si₂O₇ result is not the melt's
  Ca/Si ratio. It is the apatite energies themselves (MACE, prototype
  structures) and the crystalline-melt approximation. The DFT check
  (section 7) addresses the first.

![Composition sweep](output/cmas_sweep.png)

Full table: [`output/cmas_sweep_report.md`](output/cmas_sweep_report.md).

### 7. DFT check
[`dft/`](dft/), run on GitHub Actions
([`ebc-dft.yml`](../.github/workflows/ebc-dft.yml)): the apatite reaction
for the β-disilicates,
4 RE₂Si₂O₇ + 2 CaSiO₃ → Ca₂RE₈(SiO₄)₆O₂ + 4 SiO₂,
recomputed entirely with DFT. Quantum ESPRESSO, PBE, PseudoDojo
norm-conserving pseudopotentials with the 4f shell frozen in the core for
Lu and Yb (so Yb's partly filled 4f shell never enters), 90 Ry, full cell
and ion relaxation of all 10 structures from MACE starting points. The
42-atom apatites take about 2 h per ionic step on a GitHub runner, so
relaxations resume across jobs; the whole check took about 32 h per
apatite.

| RE₂Si₂O₇ | DFT (eV/atom) | Screen | DFT − screen |
|---|---|---|---|
| Sc | +0.066 | +0.069 | −0.002 |
| Lu | +0.041 | +0.043 | −0.002 |
| **Yb (baseline)** | +0.037 | +0.039 | −0.002 |
| Y | +0.018 | +0.034 | −0.016 |

* **Sc₂Si₂O₇ is ahead of Yb₂Si₂O₇ by 29 meV/atom in DFT**, against 30 in
  the screen. The patched apatite energies (MACE for Sc and Lu, the radius
  fit for Yb) are confirmed to within 2.5 meV/atom.
* Y is the exception, and most of it is a choice of structure: the DFT uses
  β-Y₂Si₂O₇, the EBC phase, which is 13 meV/atom above the lowest Y₂Si₂O₇
  polymorph that the screen uses. That accounts for about 11 of the
  16 meV/atom.
* Nine of ten relaxations met every convergence criterion. The Yb apatite
  stopped after 18 ionic steps with the residual force still above the
  threshold, but with its energy changing by about 0.1 meV per reactant
  atom per step and a residual pressure of 0.3 kbar. Its value is final to
  well under 1 meV/atom.
* Full report: [`output/dft_report.md`](output/dft_report.md).

## Results so far

Least prone to apatite formation (0 K, eV per atom; lower and upper bounds in brackets):

| Rank | Compound | Apatite driving force |
|---|---|---|
| 1 | Sc₂SiO₅ | +0.077 [+0.069, +0.085] |
| 2 | Sc₂Si₂O₇ | +0.069 [+0.062, +0.075] |
| 3 | Lu₂Si₂O₇ | +0.043 [+0.037, +0.049] |
| 4 | **Yb₂Si₂O₇ (baseline)** | +0.039 [+0.038, +0.040] |
| 5 | Y₂Si₂O₇ | +0.034 [+0.028, +0.040] |
| 6 | Tm₂Si₂O₇ | +0.032 [+0.026, +0.038] |
| 7 | Lu₂SiO₅ | +0.031 [+0.023, +0.039] |
| 8 | Er₂Si₂O₇ | +0.028 [+0.022, +0.034] |

Gd, Sm, Nd and La silicates are much more prone to apatite formation.

Read these numbers as a relative ranking. Most disilicate values are slightly
positive, which means the apatite reaction is not favoured against
crystalline CaSiO₃. A real CMAS melt is higher in energy than crystalline
CaSiO₃, which would shift every value toward reaction.

### Reactivity against thermal-expansion match

Objectives: highest apatite driving force, smallest |CTE − CTE(SiC)| with
CTE(SiC) = 4.7 ×10⁻⁶ K⁻¹. "Robust" means no other compound beats it on both
objectives by more than the combined uncertainty.

| Compound | Apatite driving force (eV/atom) | CTE (×10⁻⁶ K⁻¹, source) | Mismatch to SiC | Front |
|---|---|---|---|---|
| Sc₂SiO₅ | +0.077 | 7.8 (MD) | +3.1 | nominal + robust |
| Sc₂Si₂O₇ | +0.069 | 5.4 ± 0.7 (lit.) | +0.7 | nominal + robust |
| Lu₂Si₂O₇ | +0.043 | 4.8 ± 0.8 (lit.) | +0.1 | nominal + robust |
| Y₂Si₂O₇ | +0.034 | 4.65 ± 0.8 (lit.) | −0.05 | nominal + robust |
| **Yb₂Si₂O₇ (baseline)** | +0.039 | 4.45 ± 0.45 (lit.) | −0.25 | robust |
| Tm₂Si₂O₇ | +0.032 | 4.6 (MD) | −0.1 | robust |
| Er₂Si₂O₇ | +0.028 | 4.1 ± 0.8 (lit.) | −0.6 | robust |
| La₂(SiO₃)₃ | +0.007 | 4.4 (MD) | −0.3 | robust |

What this says:
* The β-disilicates of the small rare earths (Sc, Lu, Yb, Tm, Y, Er) are
  the only compounds that are good on both counts. All of them match SiC's
  thermal expansion within the measurement scatter.
* **Sc₂Si₂O₇** is the one candidate that clearly beats Yb₂Si₂O₇ on apatite
  resistance (+0.069 against +0.039 eV/atom, beyond the bounds). Its CTE
  mismatch is the largest of the β-disilicates (+0.7), but still within
  its uncertainty of the others. DFT confirms the gap (section 7); what
  would confirm it in practice is a CMAS exposure experiment on
  Sc₂Si₂O₇.
* Lu₂Si₂O₇ edges out the baseline on both counts, but by less than the
  uncertainty on either.
* Sc₂SiO₅ is the most apatite-resistant compound, but its CTE (7.8) is far
  from SiC's. The same holds for every monosilicate (MD 7.0–10.0).
* La₂(SiO₃)₃ reaches the robust set only through its CTE. It is metastable
  in MP (30 meV/atom above the hull), and its driving force is close to
  zero, so it is not a real candidate.

Full shortlist: [`output/pareto_shortlist.csv`](output/pareto_shortlist.csv),
plot: [`output/pareto_reactivity_vs_cte.png`](output/pareto_reactivity_vs_cte.png).

## Running it

The workflow needs a repository secret `MP_API_KEY` (a Materials Project API key).

```bash
gh workflow run ebc-screening.yml                                    # full run
gh workflow run ebc-screening.yml -f reuse_mace_run_id=<run id>      # reuse MACE results
gh workflow run ebc-screening.yml -f run_md=true                     # MD CTE for pairs not yet done
```

Stages: `fetch` (MP data, structures) → `mace` (8 shards: relaxations and
elastic tensors) → optional `mace-md` → `screen` (reactivity, composition
sweep, CTE, validation, Pareto). Results are uploaded as the `ebc-screening-results` artifact.

One MD (structure, temperature) pair takes 1.5–3.7 h on a GitHub-hosted
runner, so `mace-md` runs one pair per job (36 jobs). Finished pairs are kept
in [`output/md_cte_raw.json`](output/md_cte_raw.json) and skipped by later
runs; the `screen` job reads that file, so a run without `run_md` still uses
the MD CTE.

To run the screen locally, using the dependencies in `ci/`:

```bash
export MP_API_KEY=...
python fetch_mp_data.py && python mlip/export_structures.py
python mlip/mace_calc.py                      # MACE environment
python cmas_reactivity.py && python cmas_composition_sweep.py && python cte_modulus.py
python validate_literature.py && python pareto_shortlist.py
```

## Files

| File | Purpose |
|---|---|
| `fetch_mp_data.py` | MP phase-diagram entries and formation energies |
| `mlip/export_structures.py` | structures for MACE: key phases (native or substituted), oxides, CTE set |
| `mlip/mace_calc.py` | MACE relaxations and elastic tensors (sharded) |
| `mlip/mace_md_cte.py` | MACE NPT MD for thermal expansion (sharded) |
| `phase_patch.py` | fills missing phases and rebuilds Yb |
| `cmas_reactivity.py` | apatite driving force, interfacial reactions, ranking |
| `cmas_composition_sweep.py` | apatite driving force against 11 melt compositions |
| `cte_modulus.py` | moduli, CTE (MD / model), CTE mismatch to SiC |
| `validate_literature.py` | literature trend test and error summary |
| `pareto_shortlist.py` | reactivity vs CTE Pareto front and plot |
| `literature/` | literature CTE anchors, substrate values, CMAS trend |
| `output/` | results of the latest CI run |

## Limitations
* All reaction energies are 0 K DFT/MLIP energies for crystalline phases. The
  CMAS melt, kinetics and dissolution rates are not modelled.
* Patched phases are prototype structures relaxed with MACE. The apatite
  error estimate rests on only two native MP apatites (La, Ce).
* Literature CTE values were checked against the sources listed in
  `literature/cte_literature.csv`. The Yb₂SiO₅ value and the experimental
  cells in the MLIP benchmark come from secondary compilations.
* Protectiveness (does the reaction layer seal?) and a mechanism map are not
  attempted: both need melt viscosity, dissolution and diffusion kinetics,
  which a 0 K thermodynamic screen cannot provide.
* MD CTE is classical (no zero-point motion) and comes from 4 ps of
  production per temperature. It is a mean over 300–1573 K and says nothing
  about anisotropy, which matters for coating cracking.
* Eu and Ce silicates with mixed valence are excluded from the apatite measure
  (not charge-balanced as RE³⁺).
