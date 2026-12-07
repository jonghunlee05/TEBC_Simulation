"""
validate_literature.py

Checks whether the screening reproduces what experiments report, and
collects every error estimate into one report (output/validation_report.md).

Checks
  1. CMAS trend: within the RE2Si2O7 and RE2SiO5 families, reactivity should
     rise with RE3+ radius (literature/cmas_trend_literature.md). Measured as
     Spearman rho between the worst-case reaction energy and the Shannon CN8
     radius (pass: rho <= -0.5 and Yb, Lu in the less-reactive half).
     Evaluated for the apatite driving force (with -/+ sigma bounds), the
     interfacial worst case at 0 K and 1573 K, and the previous run.
  2. Apatite driving force per RE (the primary reactivity measure).
  3. MACE energy transfer error on phases MP already has; Yb2Si2O7 cross-check.
  4. MACE elastic moduli vs MP DFT; CTE model vs literature (leave-one-out).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
PREV = OUT / "previous_run" / "cmas_top_candidates_0K_unpatched.csv"

RADIUS_CN8 = {"La": 1.160, "Ce": 1.143, "Pr": 1.126, "Nd": 1.109, "Sm": 1.079,
              "Eu": 1.066, "Gd": 1.053, "Tb": 1.040, "Dy": 1.027, "Ho": 1.015,
              "Y": 1.019, "Er": 1.004, "Tm": 0.994, "Yb": 0.985, "Lu": 0.977,
              "Sc": 0.870}
FAMILIES = {"RE2Si2O7": "{r}2Si2O7", "RE2SiO5": "{r}2SiO5"}
# Sc is excluded from the trend: it is far smaller than the lanthanides and
# does not form the apatite, so it tests a different mechanism.
TREND_RE = [r for r in RADIUS_CN8 if r != "Sc"]


def trend_check(tc: pd.DataFrame, col: str, family: str) -> dict:
    tmpl = FAMILIES[family]
    want = {tmpl.format(r=r): r for r in TREND_RE}
    sub = tc[tc.formula.isin(want)].dropna(subset=[col]).copy()
    sub["radius"] = sub.rare_earth.map(RADIUS_CN8)
    if len(sub) < 4:
        return {"family": family, "screen": col, "n": len(sub), "rho": np.nan,
                "p": np.nan, "yb_lu_less_reactive_half": None, "passed": False,
                "order": ""}
    rho, p = spearmanr(sub.radius, sub[col])
    median = sub[col].median()
    small = sub[sub.rare_earth.isin(["Yb", "Lu"])]
    half_ok = bool(len(small) and (small[col] >= median).all())
    order = " > ".join(f"{r}({v:+.3f})" for r, v in
                       sub.sort_values(col)[["rare_earth", col]].itertuples(index=False))
    return {"family": family, "screen": col, "n": len(sub), "rho": rho, "p": p,
            "yb_lu_less_reactive_half": half_ok if len(small) else None,
            "passed": bool(rho <= -0.5 and half_ok), "order": order}


def main():
    lines = ["# Validation report", ""]
    tc = pd.read_csv(OUT / "cmas_top_candidates.csv")

    # --- 1. CMAS trend ----------------------------------------------------
    screens = {"apatite_dE_eV_per_atom": "apatite driving force, 0 K (primary)",
               "apatite_lo_eV_per_atom": "apatite driving force, lower bound",
               "apatite_hi_eV_per_atom": "apatite driving force, upper bound",
               "worst_case_energy_eV_per_atom": "interfacial worst case, 0 K",
               "worst_case_1573K_diagnostic_eV_per_atom": "interfacial worst case, 1573 K (diagnostic)"}
    frames = [(tc, screens)]
    if PREV.exists():
        prev = pd.read_csv(PREV)
        frames.insert(0, (prev, {"worst_case_energy_eV_per_atom": "previous run (0 K, unpatched)"}))
    rows = []
    for frame, cols in frames:
        for col, label in cols.items():
            for fam in FAMILIES:
                r = trend_check(frame, col, fam)
                r["screen"] = label
                rows.append(r)
    trend = pd.DataFrame(rows)
    trend.to_csv(OUT / "validation_cmas_trend.csv", index=False)
    lines += ["## 1. CMAS reactivity vs RE radius",
              "Target: reactivity rises with RE3+ radius (Gd > Y >= Er > Yb >= Lu). "
              "Pass if Spearman rho <= -0.5 and Yb and Lu are in the less-reactive half.", "",
              "| screen | family | n | rho | p | Yb/Lu less-reactive half | pass |",
              "|---|---|---|---|---|---|---|"]
    for r in trend.itertuples():
        lines.append(f"| {r.screen} | {r.family} | {r.n} | {r.rho:+.2f} | {r.p:.3f} | "
                     f"{r.yb_lu_less_reactive_half} | {'yes' if r.passed else 'no'} |")
    lines += ["", "Order (most -> least reactive, worst-case eV/atom):", ""]
    for r in trend.itertuples():
        lines.append(f"- {r.screen}, {r.family}: {r.order}")

    # --- 2. apatite driving force per RE ---------------------------------
    lines += ["", "## 2. Apatite driving force by rare earth (0 K)",
              "x RE silicate + 2 CaSiO3 -> Ca2RE8(SiO4)6O2 (+/- SiO2), eV per atom of reactants; "
              "negative = apatite formation favourable. The measure was chosen because apatite "
              "formation is the reported degradation mechanism, not to fit the trend.", "",
              "| RE | radius (A) | RE2Si2O7 | RE2SiO5 |", "|---|---|---|---|"]
    lookup = tc.set_index("formula")["apatite_dE_eV_per_atom"].to_dict()
    for re_elem in sorted(RADIUS_CN8, key=RADIUS_CN8.get, reverse=True):
        vals = [lookup.get(t.format(r=re_elem)) for t in FAMILIES.values()]
        fmt = lambda v: "n/a" if v is None or pd.isna(v) else f"{v:+.4f}"
        lines.append(f"| {re_elem} | {RADIUS_CN8[re_elem]:.3f} | {fmt(vals[0])} | {fmt(vals[1])} |")

    # --- 3. MACE energy transfer -------------------------------------------
    tr = pd.read_csv(OUT / "mace_transfer_validation.csv")
    nat = tr.dropna(subset=["error_eV_per_atom"])
    lines += ["", "## 3. MACE formation-from-oxides energy vs MP GGA (native phases)", "",
              f"n = {len(nat)}, RMSE = {1000*np.sqrt((nat.error_eV_per_atom**2).mean()):.1f} meV/atom, "
              f"mean = {1000*nat.error_eV_per_atom.mean():+.1f} meV/atom, "
              f"max |err| = {1000*nat.error_eV_per_atom.abs().max():.1f} meV/atom.", "",
              "| phase | n | RMSE (meV/atom) | mean (meV/atom) |", "|---|---|---|---|"]
    for ph, g in nat.groupby("phase"):
        lines.append(f"| {ph} | {len(g)} | {1000*np.sqrt((g.error_eV_per_atom**2).mean()):.1f} | "
                     f"{1000*g.error_eV_per_atom.mean():+.1f} |")
    yb = tr[tr.rare_earth == "Yb"]
    if not yb.empty:
        lines += ["", "Yb (MACE not used; meV/atom):", "",
                  "| phase | MACE | radius fit | used | sigma | source |", "|---|---|---|---|---|---|"]
        for y in yb.itertuples():
            lines.append(f"| {y.formula} | {1000*y.mace_eV_per_atom:+.1f} | "
                         f"{1000*y.radius_fit_eV_per_atom:+.1f} | {1000*y.used_eV_per_atom:+.1f} | "
                         f"{1000*y.used_sigma_eV_per_atom:.1f} | {y.used_origin} |")

    # --- 4. elastic + CTE -------------------------------------------------
    el = OUT / "elastic_mace_vs_mp.csv"
    if el.exists():
        e = pd.read_csv(el)
        lines += ["", "## 4. Elastic moduli and CTE", "",
                  f"MACE vs MP DFT ({len(e)} compounds): K MAE {e.K_err_pct.abs().mean():.1f} %, "
                  f"G MAE {e.G_err_pct.abs().mean():.1f} %."]
    cal = OUT / "cte_calibration.csv"
    if cal.exists():
        c = pd.read_csv(cal)
        rmse = np.sqrt((c.loo_residual_1e6 ** 2).mean())
        rho = spearmanr(c.alpha_raw_1e6, c.cte_1e6_per_K)[0] if len(c) > 2 else np.nan
        di = c[c.formula.str.endswith("Si2O7")].alpha_cal_1e6.mean()
        mono = c[c.formula.str.endswith("SiO5")].alpha_cal_1e6.mean()
        lines += ["", f"CTE model vs {len(c)} literature anchors: LOO RMSE {rmse:.2f} e-6/K, "
                      f"Spearman {rho:+.2f}. Mean calibrated CTE, disilicates {di:.2f} vs "
                      f"monosilicates {mono:.2f} e-6/K (literature: about 4 vs 7-8).", "",
                  "| formula | literature | model (calibrated) | LOO residual |", "|---|---|---|---|"]
        for r in c.itertuples():
            lines.append(f"| {r.formula} ({r.space_group}) | {r.cte_1e6_per_K:.1f} | "
                         f"{r.alpha_cal_1e6:.2f} | {r.loo_residual_1e6:+.2f} |")

    md = OUT / "md_cte_vs_literature.csv"
    if md.exists():
        m = pd.read_csv(md)
        lines += ["", f"MACE MD CTE (300-1573 K, no calibration) vs {len(m)} literature anchors: "
                      f"RMSE {np.sqrt((m.md_error_1e6 ** 2).mean()):.2f} e-6/K.", "",
                  "| formula | literature | MACE MD | error |", "|---|---|---|---|"]
        for r in m.itertuples():
            lines.append(f"| {r.formula} ({r.space_group}) | {r.cte_literature_1e6:.1f} | "
                         f"{r.alpha_md_1e6:.2f} +/- {r.alpha_md_sem_1e6:.2f} | {r.md_error_1e6:+.2f} |")

    (OUT / "validation_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
