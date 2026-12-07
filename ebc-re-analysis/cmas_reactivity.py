"""
cmas_reactivity.py

Rank rare-earth silicate EBC candidates by their thermodynamic tendency to
react with CMAS, using Materials Project DFT energies.

Phase diagrams are built per rare-earth element in the {RE, Si, O, Ca, Mg, Al}
chemical system from MP GGA/GGA+U entries, then patched (phase_patch.py):
  * phases MP lacks -- above all the Ca2RE8(SiO4)6O2 apatite, which MP has
    only for La and Ce -- are added from MACE-MP-0 energies;
  * Yb, which has no GGA data in MP, is rebuilt from r2SCAN anchors and a
    radius fit over its neighbours (MACE overbinds Yb phases).

Two reactivity measures, both at 0 K (DFT energies):

1. Apatite driving force (primary ranking). The degradation mechanism
   reported for RE silicates in CMAS is dissolution and reprecipitation as
   the oxyapatite Ca2RE8(SiO4)6O2. Its energy is evaluated per candidate as
       x RE_aSi_bO_c + 2 CaSiO3 (+ SiO2) -> Ca2RE8(SiO4)6O2 (+ SiO2)
   with CaSiO3 standing in for the Ca-silicate melt. eV per atom of
   reactants; more negative = more prone to apatite formation.

2. Interfacial worst case (secondary). pymatgen InterfacialReactivity
   against CaO, anorthite, MgO and a model CMAS glass; most negative
   reaction energy across proxies. In practice the CaO proxy sets it via
   CaO + SiO2 -> Ca2SiO4, which is nearly RE-independent, so this measure
   tracks silica extraction rather than RE chemistry.

Both are repeated with patched entries shifted by -/+ their sigma.
A 1573 K screen (Bartel et al. 2018 Gibbs descriptor) is kept only as a
diagnostic: the descriptor's error (~50-60 meV/atom) is as large as the
reaction energies, and it wrongly destabilises RE disilicates at 1573 K.

Input  : rare_earth_silicates.csv    (95 RE-Si-O compounds with mp_ids)
         mlip/mace_results*.json     (from mlip/mace_calc.py)
Outputs: written to output/ --
         cmas_reactivity_ranking.csv  (every mp_id, ranked by apatite driving force)
         cmas_product_map.csv         (interfacial products per compound x proxy x T)
         cmas_top_candidates.csv      (unique compounds, both measures with bounds,
                                       vs the Yb2Si2O7 baseline)
         mace_transfer_validation.csv (MACE vs MP; values used for Yb)
         run_<timestamp>.txt          (full console log of this run)
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from mp_api.client import MPRester
from pymatgen.analysis.interface_reactions import InterfacialReactivity
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core import Composition
from pymatgen.entries.computed_entries import GibbsComputedStructureEntry

import phase_patch

warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
INPUT_CSV = HERE / "rare_earth_silicates.csv"
OUTPUT_CSV = OUTPUT_DIR / "cmas_reactivity_ranking.csv"
PRODUCT_MAP_CSV = OUTPUT_DIR / "cmas_product_map.csv"
TOP_CANDIDATES_CSV = OUTPUT_DIR / "cmas_top_candidates.csv"
TRANSFER_CSV = OUTPUT_DIR / "mace_transfer_validation.csv"
CACHE_DIR = HERE / ".pd_cache"
CACHE_DIR.mkdir(exist_ok=True)

EXTENDED_CHEMSYS = True            # add Mg, Al -> required for CaAl2Si2O8 / CMAS proxies
# CMAS proxies, keyed by a short label used for the output column names.
# Model CMAS glass: 33 CaO : 9 MgO : 13 AlO1.5 : 45 SiO2 (mol%), x2 to clear fractions.
CMAS_PROXIES = {
    "CaO": "CaO",                          # basic oxide, aggressive single-oxide proxy
    "CaAl2Si2O8": "CaAl2Si2O8",            # anorthite, crystalline aluminosilicate
    "MgO": "MgO",                          # the M in CMAS
    "modelCMAS": "Ca66Mg18Al26Si90O303",   # representative CMAS glass
}
PRIMARY_THERMO = ["GGA_GGA+U"]
T_GIBBS = 1573                     # K (1300 C); diagnostic only
# Screens: label -> (temperature or None for 0 K, shift of patched entries in sigma)
SCREENS = {"0K": (None, 0), "0K_lo": (None, -1), "0K_hi": (None, +1),
           "1573K": (T_GIBBS, 0)}
PRIMARY = "0K"

APATITE = Composition("Ca2Si6O26")      # RE8 added per element below
CA_SOURCE = "CaSiO3"                    # stands in for the Ca-silicate melt

# Compounds absent from MP but needed for the trend check and the Pareto
# shortlist; their energies come from phase_patch.
EXTRA_CANDIDATES = [{"material_id": "substituted", "formula": "Yb2SiO5",
                     "rare_earth": "Yb", "space_group": "C2/c (from Lu2SiO5)"}]

BASELINE_FORMULA = "Yb2Si2O7"   # standard EBC; reference row in the top-N table
TOP_N = 15                      # rows reported as "top candidates"
RE_ELEMENTS = {"La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy",
               "Ho", "Er", "Tm", "Yb", "Lu", "Y", "Sc"}


def chemsys_for(re_elem: str) -> list[str]:
    chemsys = [re_elem, "Si", "O", "Ca"]
    if EXTENDED_CHEMSYS:
        chemsys += ["Mg", "Al"]
    return chemsys


def ensure_cache(re_elem: str) -> None:
    """Fetch and cache the GGA/GGA+U entries for an RE chemsys if missing.
    Yb is skipped: MP has no Yb GGA data; phase_patch rebuilds it."""
    cache = CACHE_DIR / f"pd_{re_elem}_ext{int(EXTENDED_CHEMSYS)}.pkl"
    if cache.exists() or re_elem == "Yb":
        return
    with MPRester(os.environ["MP_API_KEY"]) as mpr:
        entries = mpr.get_entries_in_chemsys(
            chemsys_for(re_elem), additional_criteria={"thermo_types": PRIMARY_THERMO})
    with cache.open("wb") as fh:
        pickle.dump((PhaseDiagram(entries), PRIMARY_THERMO[0]), fh)


def build_diagram(re_elem: str, temp: int | None, k_sigma: float,
                  sigma_mace: float) -> PhaseDiagram:
    entries = phase_patch.patched_entries(re_elem, k_sigma=k_sigma, sigma_mace=sigma_mace)
    if temp is not None:
        entries = GibbsComputedStructureEntry.from_entries(entries, temp=temp)
    return PhaseDiagram(entries)


def min_reaction(c1: Composition, c2: Composition, pd_: PhaseDiagram):
    """Return (most-favorable reaction energy in eV/atom, reaction string)
    along the c1-c2 mixing line. use_hull_energy=True so we evaluate the
    stable polymorph of each composition (consistent screening basis)."""
    ir = InterfacialReactivity(
        c1=c1, c2=c2, pd=pd_,
        norm=True, use_hull_energy=True,
    )
    # tuple layout: (index, mixing_ratio, e_eV_per_atom, Reaction, kJ_per_mol)
    kinks = list(ir.get_kinks())
    if not kinks:
        return None, None
    best = min(kinks, key=lambda k: k[2])
    return float(best[2]), str(best[3])


def apatite_driving_force(formula: str, re_elem: str, pd_: PhaseDiagram):
    """Energy (eV per atom of reactants) of
        x RE_aSi_bO_c + 2 CaSiO3 -> Ca2RE8Si6O26 + z SiO2
    (z < 0 means SiO2 is consumed). Reactants at their hull energy; the
    apatite at the energy of its lowest entry (MP or patched). Returns
    (energy, reaction string), or (None, reason) if the candidate is not a
    charge-balanced RE3+ silicate."""
    comp = Composition(formula)
    if set(map(str, comp.elements)) != {re_elem, "Si", "O"}:
        return None, "not an RE-Si-O compound"
    a, b, o = comp[re_elem], comp["Si"], comp["O"]
    if abs(3 * a + 4 * b - 2 * o) > 1e-6:
        return None, "not charge-balanced as RE3+ (mixed valence or reduced)"
    ap = Composition({re_elem: 8, "Ca": 2, "Si": 6, "O": 26})
    ap_entries = [e for e in pd_.all_entries
                  if e.composition.reduced_formula == ap.reduced_formula]
    if not ap_entries:
        return None, "no apatite entry"
    e_ap = min(e.energy_per_atom for e in ap_entries) * ap.num_atoms
    x = 8 / a
    z = x * b + 2 - 6                    # SiO2 balance
    hull = lambda f: pd_.get_hull_energy_per_atom(Composition(f)) * Composition(f).num_atoms
    sio2 = hull("SiO2")
    e_react = x * hull(formula) + 2 * hull(CA_SOURCE) + (-z * sio2 if z < 0 else 0)
    e_prod = e_ap + (z * sio2 if z > 0 else 0)
    n_react = x * comp.num_atoms + 2 * Composition(CA_SOURCE).num_atoms + (-3 * z if z < 0 else 0)
    lhs = f"{x:.4g} {formula} + 2 {CA_SOURCE}" + (f" + {-z:.4g} SiO2" if z < 0 else "")
    rhs = f"{ap.formula.replace(' ', '')}" + (f" + {z:.4g} SiO2" if z > 0 else "")
    return (e_prod - e_react) / n_react, f"{lhs} -> {rhs}"


# --------------------------------------------------------------------------
# Output helpers: product classification and candidate ranking
# --------------------------------------------------------------------------
def parse_products(reaction: str | None) -> list[str]:
    """Extract product formulas from the RHS of a pymatgen reaction string,
    e.g. '0.2 Y2Si2O7 + 0.8 CaO -> 0.4 Ca2SiO4 + 0.2 Y2O3' -> ['Ca2SiO4','Y2O3'].
    Returns [] for missing or errored reactions."""
    if not reaction or reaction.startswith("ERROR") or "->" not in reaction:
        return []
    rhs = reaction.split("->", 1)[1]
    return [term.split()[-1] for term in rhs.split(" + ") if term.split()]


def classify_product(formula: str) -> str:
    """Heuristic structural-family label for a product phase, inferred from its
    element signature (not from the actual crystal structure). Tuned for the
    RE-Ca-Mg-Al-Si-O chemistry of CMAS attack on rare-earth silicate EBCs."""
    try:
        comp = Composition(formula)
    except Exception:
        return "unknown"
    els = {str(e) for e in comp.elements}
    only = lambda *xs: els == set(xs)
    has = lambda *xs: all(x in els for x in xs)
    re = next(iter(els & RE_ELEMENTS), None)

    if re and has("Ca", "Si", "O") and not (els & {"Al", "Mg"}):
        return "Ca-RE apatite"          # signature CMAS degradation product
    if re and "Al" in els and "O" in els and not (els & {"Si", "Ca", "Mg"}):
        r = comp.get_atomic_fraction("Al") / comp.get_atomic_fraction(re)
        if abs(r - 5 / 3) < 0.3:
            return "RE-Al garnet"        # RE3Al5O12 (YAG-type)
        if abs(r - 1.0) < 0.3:
            return "RE aluminate perovskite"   # REAlO3
        return "RE aluminate (other)"
    if re and only(re, "Si", "O"):
        r = comp.get_atomic_fraction(re) / comp.get_atomic_fraction("Si")
        if abs(r - 1.0) < 0.2:
            return "RE disilicate"       # RE2Si2O7
        if abs(r - 2.0) < 0.3:
            return "RE monosilicate"     # RE2SiO5
        if 1.4 < r < 1.8:
            return "RE silicate apatite"
        return "RE silicate (other)"
    if re and only(re, "O"):
        return "RE oxide"
    if only("Ca", "Si", "O"):
        return "Ca silicate"             # Ca2SiO4, CaSiO3, ...
    if only("Mg", "Si", "O"):
        return "Mg silicate"             # forsterite / enstatite
    if only("Mg", "Al", "O"):
        return "spinel"                  # MgAl2O4
    if has("Ca", "Al", "Si", "O") and not re:
        return "anorthite/feldspar"
    for ox, name in (("Ca", "CaO"), ("Mg", "MgO"), ("Al", "Al2O3"), ("Si", "SiO2")):
        if only(ox, "O"):
            return name
    return "other"




def write_product_map(pair_results: dict, path: Path) -> pd.DataFrame:
    """One row per (compound, proxy, screen in 0K/1573K): the interfacial
    reaction, its products, and their structural families. A zero reaction
    energy means no favorable reaction, recorded as '(no reaction)'."""
    rows = []
    for (re_elem, formula), row in pair_results.items():
        for screen in ("0K", "1573K"):
            for label in CMAS_PROXIES:
                reaction = row.get(f"rxn_{label}_{screen}")
                energy = row.get(f"dE_{label}_{screen}")
                if energy is not None and energy > -1e-6:
                    products, families = "", "(no reaction)"
                else:
                    prods = parse_products(reaction)
                    products = ", ".join(prods)
                    families = (", ".join(sorted({classify_product(p) for p in prods}))
                                or "(unclassified)")
                rows.append({
                    "rare_earth": re_elem, "formula": formula, "proxy": label,
                    "screen": screen, "rxn_energy_eV_per_atom": energy,
                    "reaction": reaction, "products": products,
                    "product_families": families,
                })
    pm = pd.DataFrame(rows)
    pm.to_csv(path, index=False)
    return pm


def worst_case(row: dict, screen: str):
    vals = {lbl: row.get(f"dE_{lbl}_{screen}") for lbl in CMAS_PROXIES}
    vals = {k: v for k, v in vals.items() if v is not None}
    if not vals:
        return None, None
    k = min(vals, key=vals.get)
    return k, vals[k]


def write_top_candidates(pair_results: dict, path: Path) -> pd.DataFrame:
    """Unique (RE, formula) candidates ranked by apatite driving force
    (least negative = least prone to apatite formation first), with the
    interfacial worst case as a secondary measure. *_lo / *_hi re-evaluate
    with patched entries shifted by -/+ sigma."""
    rows = []
    for (re_elem, formula), row in pair_results.items():
        proxy, worst = worst_case(row, "0K")
        rec = {"rare_earth": re_elem, "formula": formula,
               "apatite_dE_eV_per_atom": row.get("apatite_0K"),
               "apatite_lo_eV_per_atom": row.get("apatite_0K_lo"),
               "apatite_hi_eV_per_atom": row.get("apatite_0K_hi"),
               "apatite_reaction": row.get("apatite_rxn"),
               "worst_case_proxy": proxy,
               "worst_case_energy_eV_per_atom": worst,
               "worst_lo_eV_per_atom": worst_case(row, "0K_lo")[1],
               "worst_hi_eV_per_atom": worst_case(row, "0K_hi")[1],
               "worst_case_1573K_diagnostic_eV_per_atom": worst_case(row, "1573K")[1],
               "patched_products": row.get("patched_products", ""),
               "is_baseline": formula == BASELINE_FORMULA}
        for lbl in CMAS_PROXIES:
            rec[f"dE0K_{lbl}_eV_per_atom"] = row.get(f"dE_{lbl}_0K")
        rows.append(rec)
    tc = (pd.DataFrame(rows)
          .sort_values(["apatite_dE_eV_per_atom", "worst_case_energy_eV_per_atom"],
                       ascending=False, na_position="last")
          .reset_index(drop=True))
    # A -sigma shift can raise the energy when the reactant and the product are
    # both patched (e.g. Yb2SiO5 and Yb apatite), so store bounds as min/max.
    for a, b in (("apatite_lo_eV_per_atom", "apatite_hi_eV_per_atom"),
                 ("worst_lo_eV_per_atom", "worst_hi_eV_per_atom")):
        lo, hi = tc[[a, b]].min(axis=1), tc[[a, b]].max(axis=1)
        tc[a], tc[b] = lo, hi
    tc.insert(0, "rank", tc.index + 1)
    base = tc.loc[tc["is_baseline"]]
    if not base.empty:
        tc["apatite_delta_vs_baseline_eV_per_atom"] = (
            tc["apatite_dE_eV_per_atom"] - base["apatite_dE_eV_per_atom"].iloc[0])
    tc.to_csv(path, index=False)
    return tc


def mace_sigma() -> float:
    """RMS error of MACE vs MP on native phases (eV/atom); also writes the
    transfer table and prints the Yb cross-checks."""
    tr = pd.DataFrame(phase_patch.transfer_report())
    tr.to_csv(TRANSFER_CSV, index=False)
    err = tr["error_eV_per_atom"].dropna()
    sigma = float(np.sqrt((err ** 2).mean()))
    print(f"MACE vs MP on {len(err)} native phases: RMSE {sigma*1000:.1f} meV/atom, "
          f"mean {err.mean()*1000:+.1f} meV/atom -> sigma for MACE-patched entries")
    print("Yb phases (formation from oxides, meV/atom): MACE | radius fit | used (sigma, origin)")
    for r in tr[tr.rare_earth == "Yb"].itertuples():
        print(f"  {r.formula:12s} {1000*r.mace_eV_per_atom:7.1f} | "
              f"{1000*r.radius_fit_eV_per_atom:7.1f} | {1000*r.used_eV_per_atom:7.1f} "
              f"(+/- {1000*r.used_sigma_eV_per_atom:.1f}, {r.used_origin})")
    return sigma


ELEMENTAL_PRODUCT = set(RE_ELEMENTS) | {"O2", "Ca", "Mg", "Al", "Si"}


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} compounds from {INPUT_CSV.name}")
    df = pd.concat([df, pd.DataFrame(EXTRA_CANDIDATES)], ignore_index=True)
    print(f"  + {len(EXTRA_CANDIDATES)} extra (not in MP): "
          + ", ".join(c["formula"] for c in EXTRA_CANDIDATES))
    sigma = mace_sigma()

    # Reactivity depends only on (RE, formula); polymorphs share the value.
    pair_results: dict[tuple[str, str], dict] = {}
    elemental_hits = []

    for re_elem in sorted(df["rare_earth"].unique()):
        sub = df[df["rare_earth"] == re_elem]
        print(f"\n=== {re_elem}: {len(sub)} entries, "
              f"{sub['formula'].nunique()} unique formulas ===")
        ensure_cache(re_elem)
        pds = {name: build_diagram(re_elem, temp, k, sigma)
               for name, (temp, k) in SCREENS.items()}
        patched = [e for e in phase_patch.patched_entries(re_elem, sigma_mace=sigma)
                   if str(e.entry_id).startswith("patch-")]
        patched_formulas = {e.composition.reduced_formula for e in patched}
        print(f"  PD: {len(pds['0K'].all_entries)} entries "
              f"({len(patched)} patched: {', '.join(sorted(patched_formulas))})")

        for formula in sorted(sub["formula"].unique()):
            c1 = Composition(formula)
            row: dict = {"rare_earth": re_elem, "formula": formula}
            for screen in ("0K", "0K_lo", "0K_hi"):
                e, rxn = apatite_driving_force(formula, re_elem, pds[screen])
                row[f"apatite_{screen}"] = e
                if screen == "0K":
                    row["apatite_rxn"] = rxn
            used_patch = set()
            for screen, pd_ in pds.items():
                for label, proxy in CMAS_PROXIES.items():
                    try:
                        e, rxn = min_reaction(c1, Composition(proxy), pd_)
                    except Exception as exc:
                        e, rxn = None, f"ERROR: {type(exc).__name__}: {exc}"
                    row[f"dE_{label}_{screen}"] = e
                    row[f"rxn_{label}_{screen}"] = rxn
                    prods = set(parse_products(rxn))
                    if screen == PRIMARY:
                        used_patch |= prods & patched_formulas
                    if (screen == PRIMARY and e is not None and e < -1e-6
                            and prods & ELEMENTAL_PRODUCT):
                        elemental_hits.append((formula, label, rxn))
            row["patched_products"] = ", ".join(sorted(used_patch))
            pair_results[(re_elem, formula)] = row
            ap = row["apatite_0K"]
            wp, wv = worst_case(row, PRIMARY)
            print(f"  {formula:14s}  apatite {'  n/a  ' if ap is None else f'{ap:+.4f}'}  "
                  f"interfacial worst {'  n/a  ' if wv is None else f'{wv:+.4f}'} ({wp})")

    print(f"\nSanity: {len(elemental_hits)} favorable 0 K reactions with elemental "
          f"products (metal / O2) -- should be 0")
    for h in elemental_hits[:10]:
        print("   ", h)

    # --- Output 1: every mp_id ---------------------------------------------
    enriched = []
    for _, row in df.iterrows():
        rxn = pair_results.get((row["rare_earth"], row["formula"]), {})
        out_row = row.to_dict()
        out_row["apatite_dE_eV_per_atom"] = rxn.get("apatite_0K")
        out_row["worst_case_0K_eV_per_atom"] = worst_case(rxn, PRIMARY)[1]
        for k, v in rxn.items():
            if k.startswith("dE_") and k.endswith(("_0K", "_1573K")):
                out_row[k + "_eV_per_atom"] = v
        enriched.append(out_row)
    out = (pd.DataFrame(enriched)
           .sort_values("apatite_dE_eV_per_atom", ascending=False, na_position="last"))
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(out)} ranked compounds to {OUTPUT_CSV.name}")

    # --- Output 2: product map -------------------------------------------
    pm = write_product_map(pair_results, PRODUCT_MAP_CSV)
    print(f"\nWrote product map ({len(pm)} reactions) to {PRODUCT_MAP_CSV.name}")
    counts = (pm[pm.screen == PRIMARY]
              .assign(family=lambda d: d["product_families"].str.split(", "))
              .explode("family")
              .groupby(["family", "proxy"]).size()
              .unstack(fill_value=0)
              .reindex(columns=list(CMAS_PROXIES), fill_value=0))
    print(f"Interfacial product families x proxy at {PRIMARY} (reaction count):")
    print(counts.to_string())

    # --- Output 3: top candidates ----------------------------------------
    tc = write_top_candidates(pair_results, TOP_CANDIDATES_CSV)
    print(f"\nWrote {len(tc)} ranked candidates to {TOP_CANDIDATES_CSV.name}")
    shown = tc.head(TOP_N)
    if not tc.loc[tc["is_baseline"]].empty:
        shown = pd.concat([shown, tc.loc[tc["is_baseline"]]]).drop_duplicates("rank")
    f4 = lambda v: "   n/a " if pd.isna(v) else f"{v:+.4f}"
    print(f"\nTop {TOP_N} by apatite driving force at 0 K ([lo, hi] = -/+ sigma):")
    for _, r in shown.iterrows():
        tag = "   [baseline]" if r["is_baseline"] else ""
        print(f"  #{int(r['rank']):<3} {r['rare_earth']:<3} {r['formula']:<18} "
              f"apatite {f4(r['apatite_dE_eV_per_atom'])} "
              f"[{f4(r['apatite_lo_eV_per_atom'])}, {f4(r['apatite_hi_eV_per_atom'])}]  "
              f"interfacial {f4(r['worst_case_energy_eV_per_atom'])}{tag}")


class _Tee:
    """A write-only stream that mirrors output to several streams at once
    (here: the real stdout and a log file), so the whole console run is
    captured verbatim without touching any of the print() calls above."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for stream in self._streams:
            stream.write(data)

    def flush(self):
        for stream in self._streams:
            stream.flush()


if __name__ == "__main__":
    log_path = OUTPUT_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.txt"
    with log_path.open("w", encoding="utf-8") as log_fh:
        sys.stdout = _Tee(sys.__stdout__, log_fh)
        try:
            main()
        finally:
            sys.stdout = sys.__stdout__
    print(f"Console log saved to {log_path.relative_to(HERE)}")
