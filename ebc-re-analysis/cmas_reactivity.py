"""
cmas_reactivity.py

Rank rare-earth silicate EBC candidates by their thermodynamic reactivity
with CMAS proxies (CaO, anorthite CaAl2Si2O8, MgO, and a model CMAS glass),
using Materials Project DFT energies and
pymatgen.analysis.interface_reactions.InterfacialReactivity.

Phase diagrams are built per rare-earth element in the {RE, Si, O, Ca, Mg, Al}
chemical system from MP GGA/GGA+U entries, then patched (phase_patch.py):
  * phases MP lacks -- above all the Ca2RE8(SiO4)6O2 apatite, which MP has
    only for La and Ce -- are added from MACE-MP-0 energies;
  * Yb, which has no GGA data in MP, is rebuilt from r2SCAN anchors + MACE.
Each diagram is evaluated twice:
  * 0 K   -- DFT formation energies (as before);
  * 1573 K (1300 C) -- Gibbs energies from the Bartel et al. (2018) SISSO
    descriptor (pymatgen GibbsComputedStructureEntry), the primary ranking.
Patched entries carry the MACE error measured on phases MP already has
(sigma); the 1573 K screen is repeated with them shifted by -/+ sigma to give
a lower/upper bound on every reaction energy.

Input  : rare_earth_silicates.csv    (95 RE-Si-O compounds with mp_ids)
         mlip/mace_results*.json     (from mlip/mace_calc.py)
Outputs: written to output/ --
         cmas_reactivity_ranking.csv  (every mp_id, least -> most reactive at 1573 K)
         cmas_product_map.csv         (products per compound x proxy x T, classified
                                       into structural families)
         cmas_top_candidates.csv      (unique compounds ranked by worst case across
                                       proxies at 1573 K, with -/+ sigma bounds,
                                       vs the Yb2Si2O7 baseline)
         mace_transfer_validation.csv (MACE vs MP error on native phases)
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
T_GIBBS = 1573                     # K (1300 C), within Bartel descriptor's 300-2000 K range
# Screens: label -> (temperature or None for 0 K, shift of patched entries in sigma)
SCREENS = {"0K": (None, 0), "1573K": (T_GIBBS, 0),
           "1573K_lo": (T_GIBBS, -1), "1573K_hi": (T_GIBBS, +1)}
PRIMARY = "1573K"

# Compounds absent from MP but needed for the trend check and the Pareto
# shortlist; their energies come from phase_patch (MACE).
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


def build_diagram(re_elem: str, temp: int | None, shift: float) -> PhaseDiagram:
    entries = phase_patch.patched_entries(re_elem, shift_eV_per_atom=shift)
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
    """One row per (compound, proxy, screen in 0K/1573K): the reaction, its
    products, and their structural families. A zero reaction energy means
    no favorable reaction, recorded as '(no reaction)'."""
    rows = []
    for (re_elem, formula), row in pair_results.items():
        for screen in ("0K", PRIMARY):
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
    """Rank unique (RE, formula) candidates by their worst-case reaction energy
    across all proxies at 1573 K -- a coating must resist every CMAS component,
    so the most reactive proxy sets the score. Least reactive (highest) first.
    `worst_lo`/`worst_hi` re-evaluate with patched entries shifted by -/+ sigma."""
    rows = []
    for (re_elem, formula), row in pair_results.items():
        proxy, worst = worst_case(row, PRIMARY)
        if worst is None:
            continue
        rec = {"rare_earth": re_elem, "formula": formula,
               "worst_case_proxy": proxy,
               "worst_case_energy_eV_per_atom": worst,
               "worst_lo_eV_per_atom": worst_case(row, "1573K_lo")[1],
               "worst_hi_eV_per_atom": worst_case(row, "1573K_hi")[1],
               "worst_case_0K_eV_per_atom": worst_case(row, "0K")[1],
               "patched_products": row.get("patched_products", ""),
               "is_baseline": formula == BASELINE_FORMULA}
        for lbl in CMAS_PROXIES:
            rec[f"dG1573_{lbl}_eV_per_atom"] = row.get(f"dE_{lbl}_{PRIMARY}")
        rows.append(rec)
    tc = (pd.DataFrame(rows)
          .sort_values("worst_case_energy_eV_per_atom", ascending=False)
          .reset_index(drop=True))
    tc.insert(0, "rank", tc.index + 1)
    base = tc.loc[tc["is_baseline"], "worst_case_energy_eV_per_atom"]
    if not base.empty:
        tc["delta_vs_baseline_eV_per_atom"] = (
            tc["worst_case_energy_eV_per_atom"] - base.iloc[0])
    tc.to_csv(path, index=False)
    return tc


def mace_sigma() -> float:
    """RMS error of MACE vs MP on native (non-oxide) phases, eV/atom."""
    tr = pd.DataFrame(phase_patch.transfer_report())
    tr.to_csv(TRANSFER_CSV, index=False)
    err = tr.loc[tr["origin"] == "native", "error_eV_per_atom"].dropna()
    sigma = float(np.sqrt((err ** 2).mean()))
    print(f"MACE transfer check on {len(err)} native phases: "
          f"RMSE {sigma*1000:.1f} meV/atom, mean {err.mean()*1000:+.1f} meV/atom "
          f"-> sigma for patched entries")
    yb = tr[(tr.rare_earth == "Yb") & (tr.phase == "RE2Si2O7")]
    if not yb.empty:
        r = yb.iloc[0]
        print(f"Yb2Si2O7 cross-check: MACE {r.mace_eV_per_atom:+.4f} vs "
              f"r2SCAN+offset {r.mp_gga_eV_per_atom:+.4f} eV/atom  [{r.origin}]")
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
        pds = {name: build_diagram(re_elem, temp, k * sigma)
               for name, (temp, k) in SCREENS.items()}
        patched = [e for e in phase_patch.patched_entries(re_elem)
                   if str(e.entry_id).startswith("patch-")]
        patched_formulas = {e.composition.reduced_formula for e in patched}
        print(f"  PD: {len(pds['0K'].all_entries)} entries "
              f"({len(patched)} patched: {', '.join(sorted(patched_formulas))})")

        for formula in sorted(sub["formula"].unique()):
            c1 = Composition(formula)
            row: dict = {"rare_earth": re_elem, "formula": formula}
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
                    if e is not None and e < -1e-6 and prods & ELEMENTAL_PRODUCT:
                        elemental_hits.append((formula, label, screen, rxn))
            row["patched_products"] = ", ".join(sorted(used_patch))
            pair_results[(re_elem, formula)] = row
            fmt = lambda v: " none  " if v is None else f"{v:+.4f}"
            print(f"  {formula:14s}  " + "  ".join(
                f"{label}: {fmt(row[f'dE_{label}_{PRIMARY}'])}" for label in CMAS_PROXIES)
                + (f"   [patched: {row['patched_products']}]" if used_patch else ""))

    print(f"\nSanity: {len(elemental_hits)} favorable reactions with elemental "
          f"products (metal / O2) -- should be 0")
    for h in elemental_hits[:10]:
        print("   ", h)

    # --- Output 1: every mp_id ---------------------------------------------
    enriched = []
    for _, row in df.iterrows():
        rxn = pair_results.get((row["rare_earth"], row["formula"]), {})
        out_row = row.to_dict()
        out_row["worst_case_1573K_eV_per_atom"] = worst_case(rxn, PRIMARY)[1]
        for k, v in rxn.items():
            if k.startswith("dE_") and k.endswith(("_0K", "_1573K")):
                out_row[k + "_eV_per_atom"] = v
        enriched.append(out_row)
    out = (pd.DataFrame(enriched)
           .sort_values("worst_case_1573K_eV_per_atom", ascending=False,
                        na_position="last"))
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
    print(f"Product families x proxy at {PRIMARY} (reaction count):")
    print(counts.to_string())

    # --- Output 3: top candidates ----------------------------------------
    tc = write_top_candidates(pair_results, TOP_CANDIDATES_CSV)
    print(f"\nWrote {len(tc)} ranked candidates to {TOP_CANDIDATES_CSV.name}")
    shown = tc.head(TOP_N)
    if not tc.loc[tc["is_baseline"]].empty:
        shown = pd.concat([shown, tc.loc[tc["is_baseline"]]]).drop_duplicates("rank")
    print(f"\nTop {TOP_N} least-reactive candidates at {T_GIBBS} K "
          f"(worst case across {len(CMAS_PROXIES)} proxies; [lo, hi] = -/+ sigma):")
    for _, r in shown.iterrows():
        tag = "   [baseline]" if r["is_baseline"] else ""
        print(f"  #{int(r['rank']):<3} {r['rare_earth']:<3} {r['formula']:<18} "
              f"{r['worst_case_energy_eV_per_atom']:+.4f} "
              f"[{r['worst_lo_eV_per_atom']:+.4f}, {r['worst_hi_eV_per_atom']:+.4f}] "
              f"eV/atom ({r['worst_case_proxy']}), 0K {r['worst_case_0K_eV_per_atom']:+.4f}"
              f"{tag}")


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
