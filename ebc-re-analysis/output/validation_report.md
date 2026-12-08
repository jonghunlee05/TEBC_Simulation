# Validation report

## 1. CMAS reactivity vs RE radius
Target: reactivity rises with RE3+ radius (Gd > Y >= Er > Yb >= Lu). Pass if Spearman rho <= -0.5 and Yb and Lu are in the less-reactive half.

| screen | family | n | rho | p | Yb/Lu less-reactive half | pass |
|---|---|---|---|---|---|---|
| previous run (0 K, unpatched) | RE2Si2O7 | 15 | +0.44 | 0.101 | False | no |
| previous run (0 K, unpatched) | RE2SiO5 | 12 | +0.73 | 0.007 | False | no |
| apatite driving force, 0 K (primary) | RE2Si2O7 | 15 | -0.76 | 0.001 | True | yes |
| apatite driving force, 0 K (primary) | RE2SiO5 | 13 | -0.92 | 0.000 | True | yes |
| apatite driving force, lower bound | RE2Si2O7 | 15 | -0.60 | 0.017 | True | yes |
| apatite driving force, lower bound | RE2SiO5 | 13 | -0.92 | 0.000 | True | yes |
| apatite driving force, upper bound | RE2Si2O7 | 15 | -0.82 | 0.000 | True | yes |
| apatite driving force, upper bound | RE2SiO5 | 13 | -0.92 | 0.000 | True | yes |
| interfacial worst case, 0 K | RE2Si2O7 | 15 | +0.33 | 0.232 | False | no |
| interfacial worst case, 0 K | RE2SiO5 | 13 | +0.75 | 0.003 | False | no |
| interfacial worst case, 1573 K (diagnostic) | RE2Si2O7 | 15 | +0.95 | 0.000 | False | no |
| interfacial worst case, 1573 K (diagnostic) | RE2SiO5 | 13 | +0.97 | 0.000 | False | no |

Order (most -> least reactive, worst-case eV/atom):

- previous run (0 K, unpatched), RE2Si2O7: Yb(-0.136) > Eu(-0.110) > Ce(-0.107) > Ho(-0.102) > Dy(-0.102) > Tb(-0.100) > Lu(-0.099) > Tm(-0.096) > Er(-0.095) > Gd(-0.093) > Y(-0.085) > Sm(-0.080) > Nd(-0.075) > La(-0.069) > Pr(-0.063)
- previous run (0 K, unpatched), RE2SiO5: Tm(-0.076) > Ho(-0.072) > Lu(-0.069) > Eu(-0.066) > Tb(-0.062) > Gd(-0.060) > Er(-0.059) > Y(-0.053) > Dy(-0.052) > Sm(-0.042) > Nd(-0.028) > La(-0.024)
- apatite driving force, 0 K (primary), RE2Si2O7: Eu(-0.003) > Nd(+0.002) > Ce(+0.005) > Tb(+0.005) > Dy(+0.006) > Pr(+0.007) > La(+0.008) > Gd(+0.009) > Sm(+0.009) > Ho(+0.013) > Er(+0.028) > Tm(+0.032) > Y(+0.034) > Yb(+0.039) > Lu(+0.043)
- apatite driving force, 0 K (primary), RE2SiO5: La(-0.026) > Nd(-0.018) > Sm(-0.016) > Gd(-0.014) > Tb(-0.009) > Eu(-0.006) > Ho(-0.006) > Tm(+0.004) > Dy(+0.008) > Y(+0.012) > Er(+0.016) > Yb(+0.019) > Lu(+0.031)
- apatite driving force, lower bound, RE2Si2O7: Eu(-0.009) > Nd(-0.004) > Tb(-0.001) > Dy(+0.000) > Pr(+0.001) > Gd(+0.002) > Sm(+0.003) > Ce(+0.005) > Ho(+0.007) > La(+0.008) > Er(+0.022) > Tm(+0.026) > Y(+0.028) > Lu(+0.037) > Yb(+0.038)
- apatite driving force, lower bound, RE2SiO5: La(-0.026) > Nd(-0.026) > Sm(-0.024) > Gd(-0.022) > Tb(-0.016) > Eu(-0.014) > Ho(-0.013) > Tm(-0.004) > Dy(+0.001) > Y(+0.004) > Er(+0.008) > Yb(+0.016) > Lu(+0.023)
- apatite driving force, upper bound, RE2Si2O7: Eu(+0.003) > Ce(+0.005) > La(+0.008) > Nd(+0.008) > Tb(+0.011) > Dy(+0.013) > Pr(+0.013) > Gd(+0.015) > Sm(+0.015) > Ho(+0.019) > Er(+0.034) > Tm(+0.038) > Yb(+0.040) > Y(+0.040) > Lu(+0.049)
- apatite driving force, upper bound, RE2SiO5: La(-0.026) > Nd(-0.010) > Sm(-0.008) > Gd(-0.006) > Tb(-0.001) > Eu(+0.002) > Ho(+0.002) > Tm(+0.011) > Dy(+0.016) > Y(+0.020) > Er(+0.024) > Yb(+0.024) > Lu(+0.039)
- interfacial worst case, 0 K, RE2Si2O7: Eu(-0.110) > Ce(-0.107) > Ho(-0.102) > Dy(-0.102) > Tb(-0.100) > Lu(-0.099) > Yb(-0.097) > Tm(-0.096) > Er(-0.095) > Gd(-0.093) > Y(-0.085) > Sm(-0.080) > Nd(-0.075) > Pr(-0.070) > La(-0.069)
- interfacial worst case, 0 K, RE2SiO5: Tm(-0.076) > Ho(-0.072) > Yb(-0.072) > Lu(-0.069) > Eu(-0.066) > Tb(-0.062) > Gd(-0.060) > Er(-0.059) > Y(-0.053) > Dy(-0.052) > Sm(-0.042) > Nd(-0.028) > La(-0.024)
- interfacial worst case, 1573 K (diagnostic), RE2Si2O7: Tm(-0.063) > Lu(-0.059) > Yb(-0.059) > Ho(-0.059) > Er(-0.059) > Dy(-0.059) > Tb(-0.059) > Y(-0.059) > Gd(-0.059) > Sm(-0.059) > Eu(-0.059) > Nd(-0.059) > Ce(-0.056) > Pr(-0.052) > La(-0.050)
- interfacial worst case, 1573 K (diagnostic), RE2SiO5: Tm(-0.054) > Lu(-0.047) > Er(-0.047) > Yb(-0.047) > Ho(-0.047) > Y(-0.047) > Dy(-0.047) > Tb(-0.047) > Gd(-0.047) > Eu(-0.047) > Sm(-0.047) > Nd(-0.046) > La(-0.032)

## 2. Apatite driving force by rare earth (0 K)
x RE silicate + 2 CaSiO3 -> Ca2RE8(SiO4)6O2 (+/- SiO2), eV per atom of reactants; negative = apatite formation favourable. The measure was chosen because apatite formation is the reported degradation mechanism, not to fit the trend.

| RE | radius (A) | RE2Si2O7 | RE2SiO5 |
|---|---|---|---|
| La | 1.160 | +0.0080 | -0.0263 |
| Ce | 1.143 | +0.0047 | n/a |
| Pr | 1.126 | +0.0066 | n/a |
| Nd | 1.109 | +0.0020 | -0.0178 |
| Sm | 1.079 | +0.0090 | -0.0158 |
| Eu | 1.066 | -0.0034 | -0.0060 |
| Gd | 1.053 | +0.0086 | -0.0139 |
| Tb | 1.040 | +0.0047 | -0.0086 |
| Dy | 1.027 | +0.0065 | +0.0083 |
| Y | 1.019 | +0.0336 | +0.0118 |
| Ho | 1.015 | +0.0132 | -0.0056 |
| Er | 1.004 | +0.0283 | +0.0161 |
| Tm | 0.994 | +0.0321 | +0.0035 |
| Yb | 0.985 | +0.0386 | +0.0195 |
| Lu | 0.977 | +0.0432 | +0.0310 |
| Sc | 0.870 | +0.0685 | +0.0769 |

## 3. MACE formation-from-oxides energy vs MP GGA (native phases)

n = 56, RMSE = 7.8 meV/atom, mean = -0.9 meV/atom, max |err| = 35.0 meV/atom.

| phase | n | RMSE (meV/atom) | mean (meV/atom) |
|---|---|---|---|
| RE2Si2O7 | 15 | 10.7 | +4.1 |
| RE2SiO5 | 13 | 3.9 | +0.7 |
| apatite | 2 | 8.2 | +8.1 |
| garnet | 11 | 4.7 | -4.1 |
| perovskite | 15 | 8.7 | -6.1 |

Yb (MACE not used; meV/atom):

| phase | MACE | radius fit | used | sigma | source |
|---|---|---|---|---|---|
| Yb2SiO5 | -118.3 | -56.6 | -56.6 | 11.3 | radius fit (deg 2, 12 REs) |
| Yb2Si2O7 | -83.8 | -67.4 | -69.9 | 2.6 | r2SCAN + neighbour GGA offset |
| CaYb4Si3O13 | -127.8 | -63.0 | -63.0 | 3.9 | radius fit (deg 2, 12 REs) |
| Yb3Al5O12 | -71.8 | -40.6 | -40.6 | 4.1 | radius fit (deg 2, 12 REs) |
| YbAlO3 | -149.2 | -10.9 | -10.9 | 5.4 | radius fit (deg 2, 12 REs) |

## 4. Elastic moduli and CTE

MACE vs MP DFT (6 compounds): K MAE 4.3 %, G MAE 6.2 %.

CTE model vs 7 literature anchors: LOO RMSE 2.37 e-6/K, Spearman +0.21. Mean calibrated CTE, disilicates 4.36 vs monosilicates 5.63 e-6/K (literature: about 4 vs 7-8).

| formula | literature | model (calibrated) | LOO residual |
|---|---|---|---|
| Sc2Si2O7 (C2/m) | 5.4 | 3.66 | -1.79 |
| Y2Si2O7 (C2/m) | 4.7 | 3.77 | -0.90 |
| Er2Si2O7 (C2/m) | 4.1 | 3.72 | -0.39 |
| Yb2Si2O7 (C2/m) | 4.5 | 7.02 | +3.41 |
| Lu2Si2O7 (C2/m) | 4.8 | 3.61 | -1.21 |
| Y2SiO5 (C2/c) | 8.4 | 3.96 | -4.70 |
| Yb2SiO5 (C2/c (from Lu2SiO5)) | 7.2 | 7.30 | +0.24 |

MACE MD CTE (300-1573 K, no calibration) vs 5 literature anchors: RMSE 0.39 e-6/K.

| formula | literature | MACE MD | error |
|---|---|---|---|
| Er2Si2O7 (C2/m) | 4.1 | 4.43 +/- 0.08 | +0.33 |
| Y2SiO5 (C2/c) | 8.4 | 7.65 +/- 0.10 | -0.71 |
| Sc2Si2O7 (C2/m) | 5.4 | 5.75 +/- 0.10 | +0.35 |
| Lu2Si2O7 (C2/m) | 4.8 | 4.72 +/- 0.11 | -0.08 |
| Y2Si2O7 (C2/m) | 4.7 | 4.46 +/- 0.15 | -0.19 |
