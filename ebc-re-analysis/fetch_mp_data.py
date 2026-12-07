"""
fetch_mp_data.py

Downloads everything the screening needs from the Materials Project into
.pd_cache/ (needs MP_API_KEY):

  pd_<RE>_ext1.pkl           GGA/GGA+U entries for {RE, Si, O, Ca, Mg, Al}
                             (Yb skipped: MP has no Yb GGA data; see phase_patch.py)
  formation_by_thermo.json   lowest formation energy per (formula, thermo type)
                             for the binary oxides and the RE2O3 / RE2SiO5 /
                             RE2Si2O7 of Yb and its neighbours; used for the
                             Yb r2SCAN anchor and its GGA offset.
"""
from __future__ import annotations

import json
import os
import warnings

from mp_api.client import MPRester

import cmas_reactivity as cr

warnings.filterwarnings("ignore")

FORMATION_RE = ["Yb", "Lu", "Er", "Tm", "Y", "Gd"]


def fetch_formation():
    path = cr.CACHE_DIR / "formation_by_thermo.json"
    if path.exists():
        return
    want = ["SiO2", "CaO", "MgO", "Al2O3"] + [
        f.format(r=r) for r in FORMATION_RE for f in ("{r}2O3", "{r}2Si2O7", "{r}2SiO5")]
    with MPRester(os.environ["MP_API_KEY"]) as m:
        docs = m.materials.thermo.search(
            formula=want, fields=["material_id", "formula_pretty", "thermo_type",
                                  "formation_energy_per_atom"])
    out: dict[str, list] = {}
    for d in docs:
        tt = getattr(d.thermo_type, "value", str(d.thermo_type))
        key = f"{d.formula_pretty}|{tt}"
        if key not in out or d.formation_energy_per_atom < out[key][0]:
            out[key] = [d.formation_energy_per_atom, str(d.material_id)]
    path.write_text(json.dumps(out, indent=1))
    print(f"formation_by_thermo.json: {len(out)} (formula, thermo) pairs")


def main():
    for re_elem in sorted(cr.RE_ELEMENTS):
        cr.ensure_cache(re_elem)
        print(f"cache ok: {re_elem}", flush=True)
    fetch_formation()


if __name__ == "__main__":
    main()
