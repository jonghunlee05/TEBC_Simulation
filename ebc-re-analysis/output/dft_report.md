# DFT check of the apatite driving force

PBE, PseudoDojo norm-conserving pseudopotentials (4f in core for Lu, Yb), 90 Ry, full cell relaxation. Reaction: 4 RE2Si2O7 + 2 CaSiO3 -> Ca2RE8Si6O26 + 4 SiO2, eV per atom of reactants. Higher = less prone to apatite formation.

## Relaxations

| Structure | Atoms | Converged | Ionic steps | Hours | Volume (A^3) | E (eV/atom) |
|---|---|---|---|---|---|---|
| CaSiO3 | 30 | yes | 7 | 5.1 | 408.1 | -505.4392 |
| SiO2 | 6 | yes | 4 | 0.1 | 93.9 | -339.7316 |
| apatite_Lu | 42 | NO | 11 | 15.9 | 499.9 | -592.3564 |
| apatite_Sc | 42 | NO | 7 | 15.8 | 481.6 | -597.8313 |
| apatite_Y | 42 | yes | 9 | 14.3 | 525.5 | -558.5934 |
| apatite_Yb | 42 | NO | 7 | 15.9 | 498.3 | -588.5918 |
| disilicate_Lu | 11 | yes | 6 | 0.7 | 138.1 | -543.2632 |
| disilicate_Sc | 11 | yes | 7 | 1.0 | 129.3 | -548.5198 |
| disilicate_Y | 11 | yes | 6 | 0.6 | 146.2 | -511.0064 |
| disilicate_Yb | 11 | yes | 16 | 1.9 | 139.8 | -539.6685 |

## Apatite driving force, DFT against the screen

| RE₂Si₂O₇ | DFT (PBE) | Screen | DFT − screen | All relaxations converged |
|---|---|---|---|---|
| Sc | +0.066 | +0.069 | -0.002 | no |
| Y | +0.018 | +0.034 | -0.016 | yes |
| Lu | +0.041 | +0.043 | -0.002 | no |
| Yb | +0.040 | +0.039 | +0.002 | no |

Not enough converged relaxations for a verdict yet.
