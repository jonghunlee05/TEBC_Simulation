"""
phase_patch.py

Fills two gaps in the Materials Project data that otherwise decide the CMAS
ranking by database coverage rather than chemistry:

1. Missing RE phases. The canonical CMAS reaction product, the apatite
   Ca2RE8(SiO4)6O2 (= CaRE4Si3O13), exists in MP only for La and Ce, so every
   other RE could not form apatite in the hull and looked artificially inert.
   Garnets, perovskites and X2 monosilicates are missing for some REs too.
   Missing phases are added from MACE-MP-0 relaxations of prototype-
   substituted structures (mlip/), placed on MP's GGA/GGA+U energy scale by
   the MACE reaction energy from the binary oxides:

       E(X) = sum_i n_i * E_hull,GGA(oxide_i) + [E_MACE(X) - sum_i n_i * E_MACE(oxide_i)]

2. Yb. MP retired its Yb GGA calculations, so Yb exists only under r2SCAN and
   the old fallback built a Yb diagram with no Yb compounds at all. Yb is
   rebuilt here on the GGA CMAS subsystem with:
     * Yb2O3 anchored to its r2SCAN formation energy (only affects reduction
       reactions, which never compete here);
     * Yb2Si2O7 from its r2SCAN formation-from-oxides energy, shifted by the
       mean GGA - r2SCAN offset of the same reaction for Lu, Tm and Er;
     * the remaining Yb phases (X2 monosilicate, apatite, garnet,
       perovskite) from a quadratic fit of formation-from-oxides energy vs
       RE3+ radius over the neighbouring REs. MACE is not used for Yb: it
       overbinds every Yb phase by 20-140 meV/atom against that trend
       (it was trained on MP's retired Yb GGA data). The fit reproduces the
       r2SCAN-based Yb2Si2O7 value to within a few meV/atom.

`transfer_report()` measures MACE's error on phases MP already has, which is
the uncertainty applied to patched entries downstream.
"""
from __future__ import annotations

import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry

HERE = Path(__file__).resolve().parent
MLIP = HERE / "mlip"
CACHE = HERE / ".pd_cache"

OXIDE_OF = {"Ca": ("CaO", 1.0), "Mg": ("MgO", 1.0),
            "Al": ("Al2O3", 0.5), "Si": ("SiO2", 1.0)}
YB_NEIGHBOURS = ["Lu", "Tm", "Er"]
GGA_TT, R2_TT = "GGA_GGA+U", "r2SCAN"


# ---------------------------------------------------------------- loaders ---
@lru_cache(None)
def _manifest():
    return json.loads((MLIP / "manifest.json").read_text())


@lru_cache(None)
def _mace():
    out = {}
    for f in sorted(MLIP.glob("mace_results*.json")):
        out.update(json.loads(f.read_text()))
    return out


@lru_cache(None)
def _formation():
    raw = json.loads((CACHE / "formation_by_thermo.json").read_text())
    return {tuple(k.split("|")): v[0] for k, v in raw.items()}


@lru_cache(None)
def _cached_entries(re_elem: str):
    with (CACHE / f"pd_{re_elem}_ext1.pkl").open("rb") as fh:
        return pickle.load(fh)[0].all_entries


def oxide_recipe(comp: Composition, re_elem: str) -> dict[str, float]:
    """Moles of binary oxides that sum to `comp` (must be charge-balanced oxide)."""
    rec = {f"{re_elem}2O3": comp[re_elem] / 2}
    for el, (ox, k) in OXIDE_OF.items():
        if comp[el] > 0:
            rec[ox] = comp[el] * k
    o_check = 1.5 * comp[re_elem] + comp["Ca"] + comp["Mg"] + 1.5 * comp["Al"] + 2 * comp["Si"]
    if abs(o_check - comp["O"]) > 1e-6:
        raise ValueError(f"{comp} is not a sum of binary oxides")
    return {k: v for k, v in rec.items() if v > 0}


def _mace_energy_fu(name: str, formula: str) -> float:
    """MACE energy per formula unit of `formula`."""
    return _mace()[name]["energy_per_atom_eV"] * Composition(formula).num_atoms


def mace_rxn_energy(name: str, formula: str, re_elem: str) -> float:
    """MACE energy of formation from binary oxides, eV per formula unit."""
    e = _mace_energy_fu(name, formula)
    for ox, n in oxide_recipe(Composition(formula), re_elem).items():
        oname = f"phase_{re_elem}_RE2O3" if ox == f"{re_elem}2O3" else f"oxide_{ox}"
        e -= n * _mace_energy_fu(oname, ox)
    return e


def r2scan_rxn_energy_per_atom(formula: str, re_elem: str, tt: str) -> float:
    """Formation-from-oxides energy (eV/atom) from MP formation energies of thermo type tt."""
    f = _formation()
    comp = Composition(formula)
    e = f[(comp.reduced_formula, tt)] * comp.num_atoms
    for ox, n in oxide_recipe(comp, re_elem).items():
        e -= n * f[(Composition(ox).reduced_formula, tt)] * Composition(ox).num_atoms
    return e / comp.num_atoms


def _structure_at_mace_volume(name: str) -> Structure:
    s = Structure.from_file(MLIP / "structures" / f"{name}.cif")
    s.scale_lattice(_mace()[name]["volume_A3"])
    return s


# ------------------------------------------------------------- patching ---
def _base_entries(re_elem: str):
    if re_elem != "Yb":
        return list(_cached_entries(re_elem))
    # GGA CMAS subsystem (no RE) taken from any GGA-built cache.
    return [e for e in _cached_entries("Lu") if "Lu" not in e.composition]


def _yb_anchor_entries(base):
    """Yb metal + Yb2O3 at the r2SCAN formation energy, on the base O reference."""
    pd_ = PhaseDiagram(base)
    mu_o = pd_.el_refs[Element("O")].energy_per_atom
    e_yb = 0.0                                     # arbitrary metal reference
    yb = ComputedStructureEntry(
        Structure(Lattice.cubic(5.485), ["Yb"] * 4,
                  [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]),
        4 * e_yb, entry_id="patch-Yb-metal", data={"origin": "anchor"})
    dhf = _formation()[("Yb2O3", R2_TT)]
    e_per_atom = (5 * dhf + 2 * e_yb + 3 * mu_o) / 5
    s = _structure_at_mace_volume("phase_Yb_RE2O3")
    yb2o3 = ComputedStructureEntry(s, e_per_atom * len(s), entry_id="patch-Yb2O3",
                                   data={"origin": "anchor (r2SCAN dHf)"})
    return [yb, yb2o3]


def yb_disilicate_offset() -> tuple[float, float]:
    """Mean and std of (GGA - r2SCAN) formation-from-oxides energy, eV/atom,
    for RE2Si2O7 of Yb's neighbours."""
    d = [r2scan_rxn_energy_per_atom(f"{r}2Si2O7", r, GGA_TT)
         - r2scan_rxn_energy_per_atom(f"{r}2Si2O7", r, R2_TT) for r in YB_NEIGHBOURS]
    return float(np.mean(d)), float(np.std(d))


# Shannon ionic radii, RE3+ in 8-fold coordination (Angstrom).
RADIUS_CN8 = {"La": 1.160, "Ce": 1.143, "Pr": 1.126, "Nd": 1.109, "Sm": 1.079,
              "Eu": 1.066, "Gd": 1.053, "Tb": 1.040, "Dy": 1.027, "Ho": 1.015,
              "Y": 1.019, "Er": 1.004, "Tm": 0.994, "Yb": 0.985, "Lu": 0.977,
              "Sc": 0.870}
# REs used for the radius fit that replaces MACE for Yb. Excluded: Yb itself,
# Ce and Eu (mixed valence under GGA+U), Sc (far outside the lanthanide range).
FIT_RE = ["La", "Pr", "Nd", "Sm", "Gd", "Tb", "Dy", "Ho", "Y", "Er", "Tm", "Lu"]
FIT_DEGREE = 2


@lru_cache(None)
def _base_pd(re_elem: str) -> PhaseDiagram:
    return PhaseDiagram(_base_entries(re_elem))


@lru_cache(None)
def mp_rxn_per_atom(re_elem: str, phase: str) -> float | None:
    """MP GGA formation-from-oxides energy (eV/atom) of the lowest polymorph
    of a native phase, or None if MP lacks it."""
    info = _manifest()["phases"].get(f"phase_{re_elem}_{phase}")
    if info is None or info["origin"] != "native" or re_elem == "Yb":
        return None
    pd_ = _base_pd(re_elem)
    comp = Composition(info["formula"])
    e_entry = min(pd_.get_hull_energy_per_atom(comp) + pd_.get_e_above_hull(e)
                  for e in pd_.all_entries
                  if e.composition.reduced_formula == comp.reduced_formula)
    ref = sum(n * pd_.get_hull_energy_per_atom(Composition(ox)) * Composition(ox).num_atoms
              for ox, n in oxide_recipe(comp, re_elem).items())
    return (e_entry * comp.num_atoms - ref) / comp.num_atoms


def best_rxn_per_atom(re_elem: str, phase: str) -> float:
    """MP value where MP has the phase, MACE otherwise (eV/atom)."""
    v = mp_rxn_per_atom(re_elem, phase)
    if v is not None:
        return v
    name = f"phase_{re_elem}_{phase}"
    formula = _manifest()["phases"][name]["formula"]
    return mace_rxn_energy(name, formula, re_elem) / Composition(formula).num_atoms


@lru_cache(None)
def radius_fit(phase: str) -> tuple[np.ndarray, float]:
    """Quadratic fit of formation-from-oxides energy (eV/atom) vs radius over
    FIT_RE; returns (coefficients, RMSE)."""
    r = np.array([RADIUS_CN8[x] for x in FIT_RE])
    e = np.array([best_rxn_per_atom(x, phase) for x in FIT_RE])
    c = np.polyfit(r, e, FIT_DEGREE)
    return c, float(np.sqrt(np.mean((e - np.polyval(c, r)) ** 2)))


def yb_rxn_per_atom(phase: str) -> tuple[float, float, str]:
    """(energy eV/atom, sigma eV/atom, origin) for a Yb phase.
    MACE is not used for Yb: it overbinds every Yb phase by 20-140 meV/atom
    against the radius trend (it was trained on MP's retired Yb GGA data)."""
    c, rmse = radius_fit(phase)
    fit = float(np.polyval(c, RADIUS_CN8["Yb"]))
    if phase == "RE2Si2O7":
        off, sd = yb_disilicate_offset()
        val = r2scan_rxn_energy_per_atom("Yb2Si2O7", "Yb", R2_TT) + off
        return val, float(np.hypot(sd, val - fit)), "r2SCAN + neighbour GGA offset"
    return fit, rmse, f"radius fit (deg {FIT_DEGREE}, {len(FIT_RE)} REs)"


def patched_entries(re_elem: str, k_sigma: float = 0.0, sigma_mace: float = 0.0):
    """Base MP entries for `re_elem` plus patch entries. Every patched entry
    carries its own sigma (MACE: `sigma_mace`; Yb: fit/anchor sigma) and is
    shifted by k_sigma * sigma (uncertainty bounds)."""
    base = _base_entries(re_elem)
    extra = _yb_anchor_entries(base) if re_elem == "Yb" else []
    pd_ = PhaseDiagram(base + extra)

    def hull_fu(formula):
        c = Composition(formula)
        return pd_.get_hull_energy_per_atom(c) * c.num_atoms

    for name, info in _manifest()["phases"].items():
        if info["re"] != re_elem:
            continue
        formula = info["formula"]
        if re_elem == "Yb" and info["phase"] == "RE2O3":
            continue                                 # anchored above
        if info["origin"] == "native" and re_elem != "Yb":
            continue                                 # MP already has it
        comp = Composition(formula)
        ref = sum(n * hull_fu(ox) for ox, n in oxide_recipe(comp, re_elem).items())
        if re_elem == "Yb":
            per_atom, sigma, origin = yb_rxn_per_atom(info["phase"])
        else:
            per_atom = mace_rxn_energy(name, formula, re_elem) / comp.num_atoms
            sigma, origin = sigma_mace, f"MACE ({info['origin']})"
        rxn = (per_atom + k_sigma * sigma) * comp.num_atoms
        s = _structure_at_mace_volume(name)
        n_fu = s.composition.num_atoms / comp.num_atoms
        extra.append(ComputedStructureEntry(
            s, (ref + rxn) * n_fu, entry_id=f"patch-{name}",
            data={"origin": origin, "phase": info["phase"], "sigma": sigma}))
    return base + extra


def transfer_report():
    """Per phase and RE: MACE vs MP GGA formation-from-oxides energy (native
    phases give the MACE error), plus the value actually used for Yb and its
    cross-checks. Returns list of dict rows."""
    rows = []
    for name, info in _manifest()["phases"].items():
        r, formula, phase = info["re"], info["formula"], info["phase"]
        if phase == "RE2O3" or name not in _mace():
            continue
        comp = Composition(formula)
        e_mace = mace_rxn_energy(name, formula, r) / comp.num_atoms
        e_mp = mp_rxn_per_atom(r, phase)
        row = {"rare_earth": r, "phase": phase, "formula": formula,
               "origin": info["origin"], "mace_eV_per_atom": e_mace,
               "mp_gga_eV_per_atom": e_mp,
               "error_eV_per_atom": None if e_mp is None else e_mace - e_mp,
               "radius_fit_eV_per_atom": float(np.polyval(radius_fit(phase)[0], RADIUS_CN8[r])),
               "used_eV_per_atom": e_mp if e_mp is not None else e_mace,
               "used_sigma_eV_per_atom": None, "used_origin": "MP" if e_mp is not None else "MACE"}
        if r == "Yb":
            val, sig, origin = yb_rxn_per_atom(phase)
            row.update(used_eV_per_atom=val, used_sigma_eV_per_atom=sig, used_origin=origin)
        rows.append(row)
    return rows
