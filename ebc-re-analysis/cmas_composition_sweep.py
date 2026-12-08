"""
cmas_composition_sweep.py

Is the apatite ranking robust to the CMAS composition?

The primary measure (cmas_reactivity.py) uses CaSiO3 as the Ca source. Here
the same apatite driving force is recomputed against a range of melt
compositions M:

    x RE_aSi_bO_c + k M  ->  Ca2RE8Si6O26 + leftover

* x = 8 / a puts all of the rare earth into the apatite;
* k is the smallest amount of M that supplies 2 Ca and the Si the apatite
  still needs (6 - x b, if positive);
* the leftover (Ca, Mg, Al, Si oxides, no RE) and M itself are taken at
  their hull energy, i.e. as the most stable crystalline assemblage of that
  bulk composition.
Energy in eV per atom of reactants. With M = CaSiO3 this is the primary
measure of cmas_reactivity.py.

Melts
  * Ca-Si series, CaO mole fraction 0.25 -> 0.67 (CaSi3O7 ... Ca2SiO4);
  * the model CMAS glass (33 CaO : 9 MgO : 13 AlO1.5 : 45 SiO2, mol%) and
    Ca-rich, Si-rich, Al-rich and Mg-rich variants of it.

For every melt: the literature trend check of validate_literature.py, the
rank correlation with the CaSiO3 ranking, and the Sc2Si2O7 - Yb2Si2O7 gap
with -/+ sigma bounds. Melts are crystalline here, as in the main screen.

What this can and cannot test: within one family (all RE2Si2O7, say) every
compound has the same x, k and leftover for a given melt, so the melt and
leftover energies are the same for all of them and only the per-atom
normalisation changes. The order within a family, and so the trend check and
the Sc2Si2O7 - Yb2Si2O7 sign, cannot change with melt composition here. The
sweep tests comparisons between families (disilicates against
monosilicates), whose stoichiometry does depend on the melt.

Inputs : .pd_cache, mlip results (as cmas_reactivity.py)
Outputs: output/cmas_sweep.csv, output/cmas_sweep_summary.csv,
         output/cmas_sweep_report.md, output/cmas_sweep.png/.svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from scipy.stats import kendalltau

import cmas_reactivity as cr
import phase_patch
from validate_literature import FAMILIES, trend_check

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
REFERENCE = "CaSiO3"
CHALLENGER = "Sc2Si2O7"
BASELINE = cr.BASELINE_FORMULA
TRACKED = ["Sc2Si2O7", "Lu2Si2O7", "Yb2Si2O7", "Y2Si2O7", "Er2Si2O7",
           "Gd2Si2O7", "Lu2SiO5", "Y2SiO5"]


def mol_pct(ca, mg, al, si):
    """Composition from mol% CaO, MgO, AlO1.5, SiO2."""
    return Composition({"Ca": ca, "Mg": mg, "Al": al, "Si": si,
                        "O": ca + mg + 1.5 * al + 2 * si})


# label -> (series, CaO fraction of the melt for ordering, composition)
MELTS = {
    "CaSi3O7": ("Ca-Si", 0.25, Composition("CaSi3O7")),
    "CaSi2O5": ("Ca-Si", 0.33, Composition("CaSi2O5")),
    "Ca2Si3O8": ("Ca-Si", 0.40, Composition("Ca2Si3O8")),
    "CaSiO3": ("Ca-Si", 0.50, Composition("CaSiO3")),
    "Ca3Si2O7": ("Ca-Si", 0.60, Composition("Ca3Si2O7")),
    "Ca2SiO4": ("Ca-Si", 0.67, Composition("Ca2SiO4")),
    "CMAS low-Ca": ("CMAS", 0.21, mol_pct(21, 9, 13, 57)),
    "CMAS model": ("CMAS", 0.33, mol_pct(33, 9, 13, 45)),
    "CMAS high-Ca": ("CMAS", 0.45, mol_pct(45, 9, 13, 33)),
    "CMAS Al-rich": ("CMAS", 0.33, mol_pct(33, 9, 25, 33)),
    "CMAS Mg-rich": ("CMAS", 0.33, mol_pct(33, 20, 13, 34)),
}


def driving_force(formula, re_elem, melt, pd_):
    comp = Composition(formula)
    if set(map(str, comp.elements)) != {re_elem, "Si", "O"}:
        return None
    a, b, o = comp[re_elem], comp["Si"], comp["O"]
    if abs(3 * a + 4 * b - 2 * o) > 1e-6:
        return None
    ap = Composition({re_elem: 8, "Ca": 2, "Si": 6, "O": 26})
    ap_e = [e.energy_per_atom for e in pd_.all_entries
            if e.composition.reduced_formula == ap.reduced_formula]
    if not ap_e:
        return None
    x = 8 / a
    si_need = 6 - x * b
    k = 2 / melt["Ca"]
    if si_need > 0:
        k = max(k, si_need / melt["Si"])
    left = {el: x * comp[el] + k * melt[el] - ap[el]
            for el in {str(e) for e in (comp + melt).elements}}
    assert left.get(re_elem, 0) < 1e-9 and min(left.values()) > -1e-9, left
    left = Composition({el: v for el, v in left.items() if v > 1e-9})
    hull = lambda c: pd_.get_hull_energy_per_atom(c) * c.num_atoms if c.num_atoms else 0.0
    e_react = x * hull(comp) + k * hull(melt)
    e_prod = min(ap_e) * ap.num_atoms + hull(left)
    return (e_prod - e_react) / (x * comp.num_atoms + k * melt.num_atoms)


def main():
    df = pd.read_csv(cr.INPUT_CSV)
    df = pd.concat([df, pd.DataFrame(cr.EXTRA_CANDIDATES)], ignore_index=True)
    sigma = cr.mace_sigma()
    screens = {k: v for k, v in cr.SCREENS.items() if v[0] is None}   # 0 K only

    rows = []
    for re_elem in sorted(df.rare_earth.unique()):
        cr.ensure_cache(re_elem)
        pds = {s: cr.build_diagram(re_elem, None, k, sigma) for s, (_, k) in screens.items()}
        for formula in sorted(df[df.rare_earth == re_elem].formula.unique()):
            for label, (series, cao, melt) in MELTS.items():
                vals = {s: driving_force(formula, re_elem, melt, pds[s]) for s in screens}
                if vals["0K"] is None:
                    continue
                rows.append({"melt": label, "series": series, "melt_cao_fraction": cao,
                             "rare_earth": re_elem, "formula": formula,
                             "dE_eV_per_atom": vals["0K"],
                             "lo_eV_per_atom": min(vals["0K_lo"], vals["0K_hi"]),
                             "hi_eV_per_atom": max(vals["0K_lo"], vals["0K_hi"]),
                             "_lo_raw": vals["0K_lo"], "_hi_raw": vals["0K_hi"]})
        print(f"{re_elem}: done", flush=True)
    sw = pd.DataFrame(rows)
    sw.drop(columns=["_lo_raw", "_hi_raw"]).to_csv(OUT / "cmas_sweep.csv", index=False)

    # --- consistency with the main screen --------------------------------
    tc = pd.read_csv(OUT / "cmas_top_candidates.csv")
    ref = sw[sw["melt"] == REFERENCE].merge(tc[["rare_earth", "formula", "apatite_dE_eV_per_atom"]],
                                         on=["rare_earth", "formula"])
    dev = (ref.dE_eV_per_atom - ref.apatite_dE_eV_per_atom).abs().max()
    print(f"\nCaSiO3 melt vs main screen: max |difference| {dev*1000:.2f} meV/atom")

    # --- per-melt summary ------------------------------------------------
    ref_rank = sw[sw["melt"] == REFERENCE].set_index(["rare_earth", "formula"]).dE_eV_per_atom
    summary = []
    for label, (series, cao, melt) in MELTS.items():
        s = sw[sw["melt"] == label].copy()
        rec = {"melt": label, "series": series, "composition": melt.formula.replace(" ", ""),
               "melt_cao_fraction": cao, "n": len(s)}
        for fam in FAMILIES:
            t = trend_check(s, "dE_eV_per_atom", fam)
            rec[f"rho_{fam}"], rec[f"passed_{fam}"] = t["rho"], t["passed"]
        joined = s.set_index(["rare_earth", "formula"]).dE_eV_per_atom.reindex(ref_rank.index)
        ok = joined.notna()
        rec["kendall_tau_vs_CaSiO3"] = kendalltau(joined[ok], ref_rank[ok])[0]
        s = s.sort_values("dE_eV_per_atom", ascending=False).reset_index(drop=True)
        rank = {f: i + 1 for i, f in enumerate(s.formula)}
        rec[f"rank_{CHALLENGER}"], rec[f"rank_{BASELINE}"] = rank.get(CHALLENGER), rank.get(BASELINE)
        c, b = (s.set_index("formula").loc[f] for f in (CHALLENGER, BASELINE))
        gaps = [c["dE_eV_per_atom"] - b["dE_eV_per_atom"], c["_lo_raw"] - b["_lo_raw"],
                c["_hi_raw"] - b["_hi_raw"]]
        rec["gap_Sc2Si2O7_minus_Yb2Si2O7"] = gaps[0]
        rec["gap_lo"], rec["gap_hi"] = min(gaps), max(gaps)
        rec["top5"] = ", ".join(s.formula.head(5))
        summary.append(rec)
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / "cmas_sweep_summary.csv", index=False)

    # --- report ----------------------------------------------------------
    fams = list(FAMILIES)
    lines = ["# CMAS composition sweep", "",
             "Apatite driving force recomputed against each melt composition "
             "(crystalline, at its hull energy). Higher = less prone to apatite formation.",
             f"With the CaSiO3 melt the sweep reproduces the main screen to "
             f"{dev*1000:.2f} meV/atom.", "",
             "| Melt | Trend " + " | Trend ".join(fams) + " | Kendall τ vs CaSiO3 | "
             "Sc2Si2O7 − Yb2Si2O7 (meV/atom) [bounds] | Rank Sc2Si2O7 / Yb2Si2O7 | Top 5 |",
             "|---|" + "---|" * len(fams) + "---|---|---|---|"]
    for r in sm.itertuples():
        trend = " | ".join(f"ρ = {getattr(r, 'rho_' + f):+.2f} "
                           f"{'pass' if getattr(r, 'passed_' + f) else 'fail'}" for f in fams)
        lines.append(f"| {r.melt} ({r.composition}) | {trend} | {r.kendall_tau_vs_CaSiO3:.2f} | "
                     f"{1000*r.gap_Sc2Si2O7_minus_Yb2Si2O7:+.1f} "
                     f"[{1000*r.gap_lo:+.1f}, {1000*r.gap_hi:+.1f}] | "
                     f"{getattr(r, 'rank_' + CHALLENGER)} / {getattr(r, 'rank_' + BASELINE)} | {r.top5} |")
    n_pos = int((sm.gap_lo > 0).sum())
    lines += ["", f"Sc2Si2O7 ahead of Yb2Si2O7 beyond the bounds in {n_pos} of {len(sm)} melts; "
              f"trend check passed for both families in "
              f"{int(sm[[f'passed_{f}' for f in fams]].all(axis=1).sum())} of {len(sm)} melts."]
    (OUT / "cmas_sweep_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # --- plot ------------------------------------------------------------
    order = sorted(MELTS, key=lambda m: (MELTS[m][0] != "Ca-Si", MELTS[m][1], m))
    xpos = {m: i for i, m in enumerate(order)}
    markers = ["o", "s", "D", "^", "v", "<", ">", "x"]
    styles = ["-", "--", "-.", ":"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, f in enumerate(TRACKED):
        d = sw[sw.formula == f].assign(x=lambda t: t["melt"].map(xpos)).sort_values("x")
        for series, part in d.groupby("series"):
            ax.plot(part.x, part.dE_eV_per_atom, color="black",
                    lw=2 if f in (CHALLENGER, BASELINE) else 0.9,
                    ls=styles[i % len(styles)], marker=markers[i], ms=4,
                    label=f if series == "Ca-Si" else None)
    ax.axvline(len([m for m in order if MELTS[m][0] == "Ca-Si"]) - 0.5, color="#999999", lw=0.8)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Apatite driving force, 0 K (eV/atom)\nhigher = less prone to apatite formation")
    ax.set_title("Apatite driving force against melt composition")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"cmas_sweep.{ext}", dpi=200)
    print("\nWrote cmas_sweep.csv, cmas_sweep_summary.csv, cmas_sweep_report.md, cmas_sweep.png/.svg")


if __name__ == "__main__":
    main()
