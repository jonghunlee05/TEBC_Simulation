# CMAS resistance of rare-earth silicate EBCs: a computational screen

**Question.** Which rare-earth (RE) silicates resist attack by molten CMAS
(calcium–magnesium–alumino-silicate deposits from sand and volcanic ash)
better than β-Yb₂Si₂O₇, today's standard environmental barrier coating
(EBC) for SiC/SiC turbine components, while still matching the substrate's
thermal expansion?

**Answer, in short.** Among 95 RE silicates, the β-disilicates of the small
rare earths (Sc, Lu, Yb, Tm, Y, Er) are the only ones that are good on both
counts. **β-Sc₂Si₂O₇ is the one candidate that clearly beats the Yb₂Si₂O₇
baseline** on resistance to apatite formation, the main CMAS degradation
reaction: by 30 meV/atom in the screen and 29 meV/atom in an independent
DFT check. Its thermal-expansion mismatch to SiC (+0.7 ×10⁻⁶ K⁻¹) is within
the uncertainty of the other β-disilicates.

![Reactivity against thermal-expansion mismatch](output/pareto_reactivity_vs_cte.png)

*Each point is a candidate. Up means less prone to apatite formation; left
means a closer thermal-expansion match to SiC. Black points form the Pareto
front, dark grey points are on it within uncertainty, and error bars are
±1σ.*

## Key results

| | |
|---|---|
| Candidates screened | 95 RE–Si–O compounds, 16 rare earths |
| Literature trend (larger RE cation → more apatite) | reproduced: Spearman ρ = −0.76 (disilicates), −0.92 (monosilicates) |
| MLIP accuracy on reaction energies | 7.8 meV/atom RMSE (MACE vs DFT, 56 phases) |
| Thermal expansion from MD vs experiment | 0.39 ×10⁻⁶ K⁻¹ RMSE, no fitting |
| DFT check of the key reaction (Sc, Lu, Yb) | agrees with the screen to within 2.5 meV/atom |
| Robust to CMAS composition | yes: 11 melt compositions tested |

**Least prone to apatite formation** (eV per atom of reactants, 0 K; ±1σ
bounds in brackets):

| Rank | Compound | Screen | DFT |
|---|---|---|---|
| 1 | Sc₂SiO₅ | +0.077 [+0.069, +0.085] | |
| 2 | **Sc₂Si₂O₇** | **+0.069** [+0.062, +0.075] | **+0.066** |
| 3 | Lu₂Si₂O₇ | +0.043 [+0.037, +0.049] | +0.041 |
| 4 | Yb₂Si₂O₇ (baseline) | +0.039 [+0.038, +0.040] | +0.037 |
| 5 | Y₂Si₂O₇ | +0.034 [+0.028, +0.040] | +0.018¹ |
| 6 | Tm₂Si₂O₇ | +0.032 [+0.026, +0.038] | |
| 7 | Lu₂SiO₅ | +0.031 [+0.023, +0.039] | |
| 8 | Er₂Si₂O₇ | +0.028 [+0.022, +0.034] | |

¹ The DFT uses β-Y₂Si₂O₇, the EBC phase. That polymorph is 13 meV/atom above
the lowest-energy Y₂Si₂O₇ used in the screen, which accounts for most of the
difference.

Gd, Sm, Nd and La silicates are far more prone to apatite formation. Read
the values as a relative ranking: a real CMAS melt sits higher in energy than
the crystalline CaSiO₃ used as reference, which would shift every value
towards reaction.

**Reactivity against thermal-expansion match** (CTE of SiC = 4.7 ×10⁻⁶ K⁻¹):

| Compound | Apatite driving force | CTE (×10⁻⁶ K⁻¹) | Mismatch to SiC | Pareto |
|---|---|---|---|---|
| Sc₂SiO₅ | +0.077 | 7.8 (MD) | +3.1 | front |
| **Sc₂Si₂O₇** | +0.069 | 5.4 ± 0.7 (exp.) | +0.7 | front |
| Lu₂Si₂O₇ | +0.043 | 4.8 ± 0.8 (exp.) | +0.1 | front |
| Y₂Si₂O₇ | +0.034 | 4.65 ± 0.8 (exp.) | −0.05 | front |
| Yb₂Si₂O₇ (baseline) | +0.039 | 4.45 ± 0.45 (exp.) | −0.25 | within uncertainty |
| Tm₂Si₂O₇ | +0.032 | 4.6 (MD) | −0.1 | within uncertainty |
| Er₂Si₂O₇ | +0.028 | 4.1 ± 0.8 (exp.) | −0.6 | within uncertainty |

* Sc₂SiO₅ is the most apatite-resistant compound, but like every
  monosilicate (MD: 7.0–10.0 ×10⁻⁶ K⁻¹) it expands far more than SiC.
* Lu₂Si₂O₇ edges out the baseline on both counts, but by less than the
  uncertainty on either.
* La₂(SiO₃)₃ also falls within uncertainty of the front, on its CTE alone.
  It is metastable (30 meV/atom above the hull) with a driving force near
  zero, so it is not a real candidate.

Full shortlist: [`output/pareto_shortlist.csv`](output/pareto_shortlist.csv).

## How it works

![Pipeline](ebc_research_pipeline_v3.svg)

*Grey boxes are outside the scope of a thermodynamic screen (see Limitations).*

### 1. Phase diagrams, and two gaps in the public data
For each rare earth, a phase diagram of the {RE, Si, O, Ca, Mg, Al} system
is built from Materials Project (MP) GGA/GGA+U data. Two gaps in that data
would otherwise decide the result:

* **The CMAS reaction product is missing.** The oxyapatite
  Ca₂RE₈(SiO₄)₆O₂ is in MP only for La and Ce. It and the other missing key
  phases (X2 monosilicate, garnet, perovskite) are built by prototype
  substitution, relaxed with the MACE-MP-0 machine-learned potential, and
  placed on the MP energy scale through their energy of formation from the
  binary oxides ([`phase_patch.py`](phase_patch.py)). On the 56 phases MP
  does have, this procedure is accurate to 7.8 meV/atom (RMSE).
* **Yb has no GGA data in MP** (MP retired it), and MACE, trained on that
  data, overbinds every Yb phase by 20–140 meV/atom. Yb is therefore rebuilt
  without MACE: Yb₂O₃ and Yb₂Si₂O₇ are anchored to MP's r2SCAN energies,
  the latter shifted by the GGA − r2SCAN offset measured on Lu, Tm and Er
  (+17.1 ± 0.4 meV/atom). Other Yb phases come from a fit of formation
  energy against RE³⁺ radius across the other rare earths. The
  [MLIP benchmark](../tebc-mlip-benchmark/) confirms the MACE failure
  independently: MACE gets the β-Yb₂Si₂O₇ cell 9 % too large.

### 2. Reactivity
* **Apatite driving force (the ranking measure):**
  x RE silicate + 2 CaSiO₃ (± SiO₂) → Ca₂RE₈(SiO₄)₆O₂ (± SiO₂), in eV per atom
  of reactants. Apatite formation is the degradation reaction seen in CMAS
  experiments on RE silicates.
* **Interfacial reactions** with CaO, anorthite, MgO and a model CMAS glass
  (pymatgen `InterfacialReactivity`) are also reported. They are dominated
  by CaO + SiO₂ → Ca₂SiO₄, which barely depends on the rare earth, so they
  do not rank the candidates.
* **Uncertainty:** each patched phase carries its own σ. The screen is
  repeated with patched energies shifted by ±σ.
* **High temperature:** a 1573 K screen with the Bartel et al. (2018) Gibbs
  descriptor is kept as a diagnostic only. The descriptor's error
  (~50–60 meV/atom) is as large as the differences being compared.

### 3. Validation against experiment
Experiments find that larger RE cations form apatite more readily
(Gd > Y ≥ Er > Yb ≥ Lu;
[`literature/cmas_trend_literature.md`](literature/cmas_trend_literature.md)).
Test: the Spearman correlation between reactivity and Shannon radius within
each family must be ≤ −0.5, with Yb and Lu in the less-reactive half.

| Measure | RE₂Si₂O₇ | RE₂SiO₅ |
|---|---|---|
| Unpatched MP data | ρ = +0.44, fail | ρ = +0.73, fail |
| Interfacial worst case | ρ = +0.33, fail | ρ = +0.75, fail |
| **Apatite driving force** | **ρ = −0.76, pass** | **ρ = −0.92, pass** |
| Apatite driving force, −σ / +σ | pass / pass | pass / pass |

The first row shows why the patching matters: on raw MP data the trend
comes out backwards. Full report:
[`output/validation_report.md`](output/validation_report.md).

### 4. Thermal expansion and stiffness
* **Elastic tensors** from MACE by finite strain. Against MP DFT tensors:
  bulk modulus 4.3 %, shear modulus 6.2 % error.
* **CTE from MACE molecular dynamics** ([`mlip/mace_md_cte.py`](mlip/mace_md_cte.py)):
  NPT MD at 300 K and 1573 K for 29 structures (supercells up to 220
  atoms), giving the mean linear CTE with no fitting to experiment:

  | Compound | Experiment | MACE MD | Error |
  |---|---|---|---|
  | β-Er₂Si₂O₇ | 4.1 ± 0.8 | 4.43 ± 0.08 | +0.33 |
  | β-Y₂Si₂O₇ | 4.65 ± 0.8 | 4.46 ± 0.15 | −0.19 |
  | β-Lu₂Si₂O₇ | 4.8 ± 0.8 | 4.72 ± 0.11 | −0.08 |
  | β-Sc₂Si₂O₇ | 5.4 ± 0.7 | 5.75 ± 0.10 | +0.35 |
  | X2-Y₂SiO₅ | 8.36 ± 0.5 | 7.65 ± 0.10 | −0.71 |

  (×10⁻⁶ K⁻¹.) The RMSE of 0.39 is inside the scatter between independent
  measurements. A Debye–Grüneisen estimate from the elastic constants was
  also tried and does not work (2.4 ×10⁻⁶ K⁻¹ error).
* **Ranking inputs:** the experimental CTE where one exists
  ([`literature/cte_literature.csv`](literature/cte_literature.csv), with
  sources), otherwise MACE MD.

### 5. Sensitivity to CMAS composition
[`cmas_composition_sweep.py`](cmas_composition_sweep.py) repeats the apatite
calculation against 11 melts: a Ca–Si series from CaSi₃O₇ to Ca₂SiO₄, and
a model CMAS glass (33 CaO : 9 MgO : 13 AlO₁.₅ : 45 SiO₂, mol%) with
Ca-, Si-, Al- and Mg-rich variants.

![Composition sweep](output/cmas_sweep.png)

Within one family (all disilicates, say) every compound has the same
reaction stoichiometry, so the order cannot change with the melt. Sc₂Si₂O₇
stays 23–32 meV/atom ahead of Yb₂Si₂O₇ throughout. Between families the
melt does matter: Ca-rich melts favour the monosilicates. That leaves the
shortlist unchanged, since the monosilicates already fail on thermal
expansion.

### 6. DFT check
The central claim rests on MACE-based apatite energies, so the reaction
4 RE₂Si₂O₇ + 2 CaSiO₃ → Ca₂RE₈(SiO₄)₆O₂ + 4 SiO₂ was recomputed for
Sc, Y, Lu and Yb entirely with DFT ([`dft/`](dft/)):

* **Setup:** Quantum ESPRESSO, PBE, PseudoDojo norm-conserving
  pseudopotentials.
* **The 4f problem:** Lu and Yb use pseudopotentials with the 4f shell
  frozen in the core, so Yb's partly filled 4f shell never enters the
  calculation.
* **Relaxations:** full cell and ion relaxations of all 10 structures.
* **Result:** DFT reproduces the screen to within 2.5 meV/atom for Sc, Lu
  and Yb, and Sc₂Si₂O₇'s lead over Yb₂Si₂O₇ is 29 meV/atom.
* **Convergence:** nine of the ten relaxations met every convergence
  criterion. The Yb apatite is converged in energy, changing by about
  0.1 meV/atom per step, but not in the force criterion.

Full report: [`output/dft_report.md`](output/dft_report.md).

## Reproducing it

Every calculation runs on free GitHub-hosted runners, through three workflows
in [`.github/workflows/`](../.github/workflows/). The screen needs a
repository secret `MP_API_KEY` (a free Materials Project API key).

| Workflow | What it does | Runtime |
|---|---|---|
| `ebc-screening.yml` | MP data → MACE (8 jobs) → optional MD (36 jobs) → reactivity, sweep, CTE, validation, Pareto | ~1 h; MD adds several hours |
| `ebc-dft.yml` | MACE pre-relaxation → Quantum ESPRESSO relaxations, 3 resumable passes | up to ~16 h per run |
| `mlip-benchmark.yml` | MACE vs DFT vs experiment for β-RE₂Si₂O₇ | minutes |

```bash
gh workflow run ebc-screening.yml                                  # full screen
gh workflow run ebc-screening.yml -f reuse_mace_run_id=<run id>    # reuse MACE results
gh workflow run ebc-screening.yml -f run_md=true                   # MD pairs not yet done
gh workflow run ebc-dft.yml                                        # DFT check
```

The long MD and DFT calculations are split into jobs that fit the 6-hour
runner limit. Finished work is stored in
[`output/md_cte_raw.json`](output/md_cte_raw.json) and
[`output/dft_raw.json`](output/dft_raw.json), so later runs continue where
earlier ones stopped. Pinned dependencies are in [`ci/`](ci/).

## Files

| Path | Purpose |
|---|---|
| `fetch_mp_data.py` | MP phase-diagram entries and formation energies |
| `mlip/export_structures.py` | structures for MACE (native or substituted phases, oxides, CTE set) |
| `mlip/mace_calc.py` | MACE relaxations and elastic tensors |
| `mlip/mace_md_cte.py` | MACE NPT molecular dynamics for thermal expansion |
| `phase_patch.py` | fills the missing phases and rebuilds Yb |
| `cmas_reactivity.py` | apatite driving force, interfacial reactions, ranking |
| `cmas_composition_sweep.py` | apatite driving force against 11 melt compositions |
| `cte_modulus.py` | moduli, thermal expansion, mismatch to SiC |
| `validate_literature.py` | literature trend test and error summary |
| `pareto_shortlist.py` | Pareto front and plot |
| `dft/` | Quantum ESPRESSO check: structures, driver, analysis |
| `literature/` | experimental CTE values (with sources), substrate data, CMAS trend |
| `output/` | all results, as produced by the CI runs |

## Limitations
* Reaction energies are 0 K energies of crystalline phases. The CMAS melt,
  dissolution kinetics and diffusion are not modelled, so the screen ranks
  thermodynamic tendency, not attack rate. For the same reason it does not
  address whether a reaction layer seals the coating, or map degradation
  mechanisms.
* Patched phases are prototype structures relaxed with MACE. The DFT check
  covers the apatites of Sc, Y, Lu and Yb, not every patched phase.
* MD thermal expansion is classical (no zero-point motion), a mean over
  300–1573 K, and ignores anisotropy, which matters for coating cracking.
* Experimental CTE values for the same compound differ by up to
  1.3 ×10⁻⁶ K⁻¹ between studies; the uncertainties used reflect that. The
  Yb₂SiO₅ value comes from a secondary compilation.
* Mixed-valence Eu and Ce silicates are excluded from the apatite measure.
* The Sc₂Si₂O₇ result is a computational prediction. A CMAS exposure
  experiment would be the real test.
