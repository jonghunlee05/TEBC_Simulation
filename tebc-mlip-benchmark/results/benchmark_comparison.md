# β-RE₂Si₂O₇: MACE against DFT and experiment

Volume per formula unit, MACE relative to each reference (PBE typically overestimates volumes by 1-3 %; the MP input CIFs are probably r2SCAN-relaxed for at least Lu, Sc and Yb, see the docstring).

Experiment: J. Adv. Ceram. (2024), (Lu1/7Yb1/7Sc1/7Er1/7Y1/7Ho1/7Dy1/7)2Si2O7 paper, comparison table (https://doaj.org/article/33f79f20284342a0ba3e323fd103ab68).

| RE | Model | vs MP input | vs our PBE (QE) | vs experiment | MP input vs exp. | our PBE vs exp. |
|---|---|---|---|---|---|---|
| Y | MACE-MP-0 medium | +3.0% | +1.0% | n/a | n/a | n/a |
| Yb | MACE-MP-0 medium | +11.4% | +9.1% | +9.9% | -1.4% | +0.7% |
| Lu | MACE-MP-0 medium | +3.1% | +1.1% | +0.8% | -2.3% | -0.4% |
| Er | MACE-MP-0 medium | +3.1% | n/a | +1.9% | -1.2% | n/a |
| Sc | MACE-MP-0 medium | +2.4% | +0.6% | +3.0% | +0.6% | +2.4% |
| Y | MACE-MP-0 small | +3.1% | +1.1% | n/a | n/a | n/a |
| Yb | MACE-MP-0 small | +10.5% | +8.3% | +9.0% | -1.4% | +0.7% |
| Lu | MACE-MP-0 small | +3.0% | +1.0% | +0.6% | -2.3% | -0.4% |

Lattice parameters, MACE relative to experiment (a / b / c):

| RE | Model | a | b | c |
|---|---|---|---|---|
| Yb | MACE-MP-0 medium | +1.3% | +3.2% | +4.8% |
| Lu | MACE-MP-0 medium | -0.3% | +0.3% | +0.9% |
| Er | MACE-MP-0 medium | +0.2% | +0.6% | +1.2% |
| Sc | MACE-MP-0 medium | +0.5% | +1.0% | +1.5% |
| Yb | MACE-MP-0 small | +0.4% | +4.9% | +3.3% |
| Lu | MACE-MP-0 small | -0.2% | +0.3% | +0.7% |
