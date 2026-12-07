"""
export_structures.py  (run in the `ebc` env: needs pymatgen + mp_api)

Writes the crystal structures that the MACE step (mace_calc.py, `tebc` env)
relaxes, plus a manifest describing where every structure came from.

Three groups:

1. phase_*  -- six key RE-bearing phases for every rare earth:
               RE2O3, RE2SiO5, RE2Si2O7, CaRE4Si3O13 (Ca2RE8(SiO4)6O2 apatite),
               RE3Al5O12 (garnet), REAlO3 (perovskite).
               Source = the RE's own lowest-e_hull MP entry if MP has the
               composition ("native"), otherwise the native structure of the
               nearest-ionic-radius RE that has it, with RE swapped and the
               volume rescaled ("substituted"). Native entries are used to
               measure MACE error; substituted ones patch the phase diagrams.
               Yb has no GGA data in MP, so Yb2O3 and Yb2Si2O7 come from the
               r2SCAN entries (mp-2814, mp-4300).
2. oxide_*  -- binary-oxide references (SiO2, CaO, MgO, Al2O3), MP GGA ground states.
3. cte_*    -- stable (e_hull <= 0.05 eV/atom), insulating screening candidates
               plus every beta (C2/m) RE2Si2O7, for elastic constants -> CTE.
"""
from __future__ import annotations

import json
import os
import pickle
import warnings
from pathlib import Path

import pandas as pd
from mp_api.client import MPRester
from pymatgen.core import Composition, Structure

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "structures"
OUT.mkdir(exist_ok=True)
CACHE = ROOT / ".pd_cache"

# Shannon ionic radii, RE3+ in 8-fold coordination (Angstrom).
RADIUS_CN8 = {"La": 1.160, "Ce": 1.143, "Pr": 1.126, "Nd": 1.109, "Sm": 1.079,
              "Eu": 1.066, "Gd": 1.053, "Tb": 1.040, "Dy": 1.027, "Ho": 1.015,
              "Y": 1.019, "Er": 1.004, "Tm": 0.994, "Yb": 0.985, "Lu": 0.977,
              "Sc": 0.870}
RE_LIST = list(RADIUS_CN8)
PHASES = {"RE2O3": "{r}2O3", "RE2SiO5": "{r}2SiO5", "RE2Si2O7": "{r}2Si2O7",
          "apatite": "Ca{r}4Si3O13", "garnet": "{r}3Al5O12",
          "perovskite": "{r}AlO3"}
YB_R2SCAN = {"RE2O3": "mp-2814", "RE2Si2O7": "mp-4300"}
OXIDES = ["SiO2", "CaO", "MgO", "Al2O3"]


def load_pd(re_elem):
    with (CACHE / f"pd_{re_elem}_ext1.pkl").open("rb") as fh:
        return pickle.load(fh)[0]


def native_entry(pd_, formula):
    rf = Composition(formula).reduced_formula
    cands = [e for e in pd_.all_entries if e.composition.reduced_formula == rf]
    if not cands:
        return None
    return min(cands, key=pd_.get_e_above_hull)


def main():
    manifest = {"phases": {}, "oxides": {}, "cte": {}}
    pds = {r: load_pd(r) for r in RE_LIST if r != "Yb"}   # Yb cache has no Yb phases

    with MPRester(os.environ["MP_API_KEY"]) as mpr:
        # --- 1. key phases ------------------------------------------------
        natives: dict[tuple[str, str], tuple[Structure, str]] = {}
        for r, pd_ in pds.items():
            for key, tmpl in PHASES.items():
                e = native_entry(pd_, tmpl.format(r=r))
                if e is not None:
                    natives[(r, key)] = (e.structure, e.entry_id)
        for key, mpid in YB_R2SCAN.items():
            natives[("Yb", key)] = (mpr.get_structure_by_material_id(mpid), mpid)

        for r in RE_LIST:
            for key, tmpl in PHASES.items():
                name = f"phase_{r}_{key}"
                if (r, key) in natives:
                    s, src = natives[(r, key)]
                    info = {"origin": "native", "source": src}
                else:
                    donors = [d for d in RE_LIST if (d, key) in natives and d != r
                              and not (d == "Yb")]
                    d = min(donors, key=lambda x: abs(RADIUS_CN8[x] - RADIUS_CN8[r]))
                    s, src = natives[(d, key)]
                    s = s.copy()
                    s.replace_species({d: r})
                    s.scale_lattice(s.volume * (RADIUS_CN8[r] / RADIUS_CN8[d]) ** 3)
                    info = {"origin": "substituted", "source": src, "donor": d}
                s.to(filename=str(OUT / f"{name}.cif"))
                info.update(re=r, phase=key,
                            formula=Composition(tmpl.format(r=r)).reduced_formula,
                            nsites=len(s))
                manifest["phases"][name] = info

        # --- 2. binary-oxide references ----------------------------------
        ref_pd = pds["Lu"]
        for ox in OXIDES:
            e = native_entry(ref_pd, ox)
            e.structure.to(filename=str(OUT / f"oxide_{ox}.cif"))
            manifest["oxides"][f"oxide_{ox}"] = {"formula": ox, "source": e.entry_id,
                                                 "nsites": len(e.structure)}

        # --- 3. CTE / elastic set ----------------------------------------
        df = pd.read_csv(ROOT / "rare_earth_silicates.csv")
        best = df.sort_values("e_above_hull").groupby(["rare_earth", "formula"]).head(1)
        sel = best[(best.e_above_hull <= 0.05) & (best.band_gap > 1.0)]
        beta = df[(df.space_group == "C2/m") & df.formula.str.endswith("Si2O7")]
        cte = pd.concat([sel, beta]).drop_duplicates("material_id")
        for _, row in cte.iterrows():
            s = mpr.get_structure_by_material_id(row.material_id)
            name = f"cte_{row.material_id}_{row.formula}"
            s.to(filename=str(OUT / f"{name}.cif"))
            manifest["cte"][name] = {"material_id": row.material_id,
                                     "formula": row.formula, "re": row.rare_earth,
                                     "space_group": row.space_group,
                                     "e_above_hull": float(row.e_above_hull),
                                     "nsites": len(s)}
        # Yb2SiO5 is absent from MP entirely; reuse the substituted X2 phase.
        manifest["cte"]["phase_Yb_RE2SiO5"] = {
            "material_id": "substituted", "formula": "Yb2SiO5", "re": "Yb",
            "space_group": "C2/c (from Lu2SiO5)", "e_above_hull": None,
            "nsites": manifest["phases"]["phase_Yb_RE2SiO5"]["nsites"]}

    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n_sub = sum(v["origin"] == "substituted" for v in manifest["phases"].values())
    print(f"phases: {len(manifest['phases'])} ({n_sub} substituted), "
          f"oxides: {len(manifest['oxides'])}, cte: {len(manifest['cte'])}")


if __name__ == "__main__":
    main()
