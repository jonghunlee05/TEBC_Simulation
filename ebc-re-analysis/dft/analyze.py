"""
analyze.py  (`analyze` job of ebc-dft.yml)

DFT check of the apatite driving force for the β-disilicates

    4 RE2Si2O7 + 2 CaSiO3 -> Ca2RE8Si6O26 + 4 SiO2      (54 reactant atoms)

for RE = Sc, Y, Lu, Yb, all from one consistent set of PBE calculations
(run_qe.py), compared with the screen (MP GGA + MACE-patched apatite, or the
radius fit for Yb; output/cmas_top_candidates.csv).

Notes on the comparison
  * The DFT uses β-Y2Si2O7 (C2/m), the phase found in EBCs; the screen uses
    the lowest-energy Y2Si2O7 entry in MP, a 132-atom triclinic cell that is
    too large for these runners. For Sc, Lu and Yb the β phase is the MP
    ground state. A second comparison therefore puts the screen on the β
    phase too, by shifting it with MP's own energy of β above the ground
    state (rare_earth_silicates.csv): 4 RE2Si2O7 = 44 of the 54 atoms.
  * Unconverged relaxations are reported, flagged, and left out of the
    verdict.

Inputs : dft/state/*.json (this run), output/dft_raw.json (earlier runs)
Outputs: output/dft_raw.json (merged state, seeds the next run),
         output/dft_reaction_energies.csv, output/dft_report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "output"
RAW = OUT / "dft_raw.json"
RES = ["Sc", "Y", "Lu", "Yb"]
BASELINE, CHALLENGER = "Yb", "Sc"
FU_ATOMS = {"apatite": 42, "disilicate": 11, "CaSiO3": 5, "SiO2": 3}
MP_TABLE = HERE.parent / "rare_earth_silicates.csv"


def beta_offset(re_: str) -> float:
    """MP energy (eV/atom) of the β (C2/m) disilicate above its ground state."""
    mp = pd.read_csv(MP_TABLE)
    row = mp[(mp.formula == f"{re_}2Si2O7") & (mp.space_group == "C2/m")]
    return float(row.e_above_hull.min()) if len(row) else 0.0


def merged_state(state_dir: Path) -> dict:
    out = json.loads(RAW.read_text()) if RAW.exists() else {}
    for f in sorted(state_dir.glob("*.json")) if state_dir.exists() else []:
        for name, rec in json.loads(f.read_text()).items():
            old = out.get(name)
            key = lambda r: (r.get("converged", False), r.get("ionic_steps_total", 0))
            if old is None or key(rec) >= key(old):
                out[name] = rec
    return dict(sorted(out.items()))


def per_fu(rec, kind):
    return rec["energy_eV"] / rec["natoms"] * FU_ATOMS[kind]


def main():
    state = merged_state(HERE / "state")
    OUT.mkdir(exist_ok=True)
    RAW.write_text(json.dumps(state, indent=1))
    lines = ["# DFT check of the apatite driving force", "",
             "PBE, PseudoDojo norm-conserving pseudopotentials (4f in core for Lu, Yb), "
             "90 Ry, full cell relaxation. Reaction: "
             "4 RE2Si2O7 + 2 CaSiO3 -> Ca2RE8Si6O26 + 4 SiO2, eV per atom of reactants. "
             "Higher = less prone to apatite formation.", "",
             "## Relaxations", "",
             "| Structure | Atoms | Converged | Ionic steps | Hours | Volume (A^3) | E (eV/atom) |",
             "|---|---|---|---|---|---|---|"]
    for name, r in state.items():
        e = r.get("energy_eV")
        lines.append(f"| {name} | {r['natoms']} | {'yes' if r['converged'] else 'NO'} | "
                     f"{r['ionic_steps_total']} | {r['seconds_total']/3600:.1f} | "
                     f"{r['volume_A3']:.1f} | {e / r['natoms'] if e else float('nan'):.4f} |")

    tc = pd.read_csv(OUT / "cmas_top_candidates.csv")
    screen = tc.set_index("formula").apatite_dE_eV_per_atom
    rows = []
    need_common = ["CaSiO3", "SiO2"]
    for re_ in RES:
        names = {"apatite": f"apatite_{re_}", "disilicate": f"disilicate_{re_}",
                 "CaSiO3": "CaSiO3", "SiO2": "SiO2"}
        if any(n not in state or state[n].get("energy_eV") is None for n in names.values()):
            rows.append({"rare_earth": re_, "dft_eV_per_atom": None})
            continue
        e = {k: per_fu(state[n], k) for k, n in names.items()}
        dE = (e["apatite"] + 4 * e["SiO2"] - 4 * e["disilicate"] - 2 * e["CaSiO3"]) / 54
        conv = all(state[n]["converged"] for n in names.values())
        rows.append({"rare_earth": re_, "formula": f"{re_}2Si2O7", "dft_eV_per_atom": dE,
                     "screen_eV_per_atom": screen.get(f"{re_}2Si2O7"),
                     "screen_beta_eV_per_atom": (screen.get(f"{re_}2Si2O7")
                                                 - 4 * 11 * beta_offset(re_) / 54),
                     "all_converged": conv})
    df = pd.DataFrame(rows)
    if "screen_eV_per_atom" in df:
        df["dft_minus_screen_eV_per_atom"] = df.dft_eV_per_atom - df.screen_eV_per_atom
        df["dft_minus_screen_beta_eV_per_atom"] = (df.dft_eV_per_atom
                                                   - df.screen_beta_eV_per_atom)
    df.to_csv(OUT / "dft_reaction_energies.csv", index=False)

    lines += ["", "## Apatite driving force, DFT against the screen", "",
              "| RE₂Si₂O₇ | DFT (PBE) | Screen | DFT − screen | Screen, β phase | "
              "DFT − screen (β) | All relaxations converged |",
              "|---|---|---|---|---|---|---|"]
    f3 = lambda v: "n/a" if v is None or pd.isna(v) else f"{v:+.3f}"
    for r in df.to_dict("records"):
        lines.append(f"| {r['rare_earth']} | {f3(r.get('dft_eV_per_atom'))} | "
                     f"{f3(r.get('screen_eV_per_atom'))} | "
                     f"{f3(r.get('dft_minus_screen_eV_per_atom'))} | "
                     f"{f3(r.get('screen_beta_eV_per_atom'))} | "
                     f"{f3(r.get('dft_minus_screen_beta_eV_per_atom'))} | "
                     f"{'yes' if r.get('all_converged') else 'no'} |")
    lines += ["", "\"Screen, β phase\" moves the screen onto β-RE₂Si₂O₇, the phase the "
              "DFT uses, with MP's energy of β above the ground state (non-zero for Y "
              "only, where the MP ground state is a 132-atom triclinic cell)."]
    ok = df.dropna(subset=["dft_eV_per_atom"])
    ok = ok[ok.all_converged] if "all_converged" in ok else ok
    if len(ok) >= 2:
        d = ok.sort_values("dft_eV_per_atom", ascending=False)
        s = ok.sort_values("screen_eV_per_atom", ascending=False)
        lines += ["", f"DFT order (least prone first): {' > '.join(d.rare_earth)}",
                  f"Screen order: {' > '.join(s.rare_earth)}"]
        idx = ok.set_index("rare_earth")
        if {BASELINE, CHALLENGER} <= set(idx.index):
            g_dft = idx.dft_eV_per_atom[CHALLENGER] - idx.dft_eV_per_atom[BASELINE]
            g_scr = idx.screen_eV_per_atom[CHALLENGER] - idx.screen_eV_per_atom[BASELINE]
            lines.append(f"Sc2Si2O7 − Yb2Si2O7: DFT {1000*g_dft:+.1f} meV/atom, "
                         f"screen {1000*g_scr:+.1f} meV/atom.")
    else:
        lines += ["", "Not enough converged relaxations for a verdict yet."]
    (OUT / "dft_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
