"""
compare_reference.py  (GitHub Actions: .github/workflows/mlip-benchmark.yml)

Compares the MACE relaxations of beta-RE2Si2O7 (results/*.json) with three
references:
  * the Materials Project input CIFs (stored in the JSON). The JSON labels
    them "DFT-PBE", but the Lu, Sc and Yb CIFs are 2-3 % smaller than MP's
    PBE (GGA) structures and match MP's default structures instead,
    probably r2SCAN-relaxed (MP has no PBE Yb at all), so they are called
    "MP input" here;
  * our own DFT-PBE relaxation (Quantum ESPRESSO, PseudoDojo, 4f in core for
    Lu and Yb) from ../ebc-re-analysis/output/dft_raw.json, where present;
  * experiment, from the compilation table in the J. Adv. Ceram. (2024)
    high-entropy disilicate paper (secondary source; no beta-Y2Si2O7 value
    was found in a form that could be retrieved).
Lattice parameters are for the conventional C2/m cell; volume per formula
unit is compared as well, since it does not depend on the cell setting.

Outputs: results/benchmark_comparison.csv, results/benchmark_comparison.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DFT_RAW = HERE.parent / "ebc-re-analysis" / "output" / "dft_raw.json"
EXP_SOURCE = ("J. Adv. Ceram. (2024), (Lu1/7Yb1/7Sc1/7Er1/7Y1/7Ho1/7Dy1/7)2Si2O7 paper, "
              "comparison table (https://doaj.org/article/33f79f20284342a0ba3e323fd103ab68)")
# a, b, c (A), beta (deg), conventional C2/m cell, Z = 2
EXPERIMENT = {
    "Yb": (6.802, 8.875, 4.703, 102.1),
    "Lu": (6.778, 8.848, 4.724, 102.0),
    "Er": (6.843, 8.939, 4.720, 101.7),
    "Sc": (6.508, 8.506, 4.677, 102.7),
}


def mono_volume(a, b, c, beta):
    return a * b * c * np.sin(np.radians(beta))


def conventional_from_dft(rec):
    """a, b, c, beta of the conventional cell of a relaxed primitive cell."""
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    at = rec["atoms"]
    s = Structure(Lattice(at["cell"]), at["symbols"], at["positions"], coords_are_cartesian=True)
    conv = SpacegroupAnalyzer(s, symprec=0.05).get_conventional_standard_structure()
    a, b, c, _, beta, _ = conv.lattice.parameters
    return a, b, c, beta, s.volume / (len(s) / 11)


def main():
    rows = []
    dft = json.loads(DFT_RAW.read_text()) if DFT_RAW.exists() else {}
    for f in sorted((HERE / "results").glob("relaxation_results_*.json")):
        for r in json.loads(f.read_text()):
            re_ = r["label"].split("-")[1].split("2")[0]
            fu = r["n_atoms"] / 11
            mp = r["lattice"]["dft_pbe"]
            ml = r["lattice"]["mace_relaxed"]
            row = {"rare_earth": re_, "model": f"{r['model']['name']} {r['model']['variant']}"}
            for tag, p in (("mp_pbe", mp), ("mace", ml)):
                for k in ("a", "b", "c", "beta"):
                    row[f"{tag}_{k}"] = p[k]
                # the CIFs are the 22-atom conventional cell (Z = 2)
                row[f"{tag}_V_fu"] = mono_volume(p["a"], p["b"], p["c"], p["beta"]) / fu
            if re_ in EXPERIMENT:
                a, b, c, beta = EXPERIMENT[re_]
                row.update(exp_a=a, exp_b=b, exp_c=c, exp_beta=beta,
                           exp_V_fu=mono_volume(a, b, c, beta) / 2)
            rec = dft.get(f"disilicate_{re_}")
            if rec and rec.get("converged"):
                a, b, c, beta, vfu = conventional_from_dft(rec)
                row.update(qe_pbe_a=a, qe_pbe_b=b, qe_pbe_c=c, qe_pbe_beta=beta, qe_pbe_V_fu=vfu)
            rows.append(row)
    df = pd.DataFrame(rows)
    for ref in ("mp_pbe", "qe_pbe", "exp"):
        if f"{ref}_V_fu" in df:
            for k in ("a", "b", "c", "V_fu"):
                df[f"mace_vs_{ref}_{k}_pct"] = 100 * (df[f"mace_{k}"] / df[f"{ref}_{k}"] - 1)
    if "exp_V_fu" in df:
        for ref in ("mp_pbe", "qe_pbe"):
            if f"{ref}_V_fu" in df:
                df[f"{ref}_vs_exp_V_fu_pct"] = 100 * (df[f"{ref}_V_fu"] / df.exp_V_fu - 1)
    df.to_csv(HERE / "results" / "benchmark_comparison.csv", index=False)

    pct = lambda v: "n/a" if pd.isna(v) else f"{v:+.1f}%"
    lines = ["# β-RE₂Si₂O₇: MACE against DFT and experiment", "",
             "Volume per formula unit, MACE relative to each reference "
             "(PBE typically overestimates volumes by 1-3 %; the MP input CIFs are probably "
             "r2SCAN-relaxed for at least Lu, Sc and Yb, see the docstring).", "",
             f"Experiment: {EXP_SOURCE}.", "",
             "| RE | Model | vs MP input | vs our PBE (QE) | vs experiment | MP input vs exp. | our PBE vs exp. |",
             "|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        lines.append(f"| {r['rare_earth']} | {r['model']} | {pct(r.get('mace_vs_mp_pbe_V_fu_pct'))} | "
                     f"{pct(r.get('mace_vs_qe_pbe_V_fu_pct'))} | {pct(r.get('mace_vs_exp_V_fu_pct'))} | "
                     f"{pct(r.get('mp_pbe_vs_exp_V_fu_pct'))} | {pct(r.get('qe_pbe_vs_exp_V_fu_pct'))} |")
    lines += ["", "Lattice parameters, MACE relative to experiment (a / b / c):", "",
              "| RE | Model | a | b | c |", "|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        if not pd.isna(r.get("exp_a", np.nan)):
            lines.append(f"| {r['rare_earth']} | {r['model']} | {pct(r['mace_vs_exp_a_pct'])} | "
                         f"{pct(r['mace_vs_exp_b_pct'])} | {pct(r['mace_vs_exp_c_pct'])} |")
    (HERE / "results" / "benchmark_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
