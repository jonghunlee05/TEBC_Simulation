"""
pareto_shortlist.py

Combines CMAS reactivity and CTE mismatch to SiC into a Pareto shortlist.

Objectives
  * maximise the apatite driving force at 0 K (less negative = less prone to
    apatite formation), with -/+ sigma bounds from the patched entries
  * minimise |alpha - alpha_SiC|, using the literature CTE where one exists
    (its reported uncertainty) and MACE MD otherwise (its RMSE against
    the literature anchors), and the Debye-Grueneisen model only as a last
    resort (its leave-one-out error)
Fronts
  * nominal Pareto front on central values;
  * robust front: a candidate is kept unless another candidate beats it on
    both objectives by more than the combined uncertainty (reactivity
    half-width of [lo, hi]; CTE sigma). This is the defensible shortlist.

Inputs : output/cmas_top_candidates.csv, output/cte_modulus.csv
Outputs: output/pareto_shortlist.csv, output/pareto_reactivity_vs_cte.png/.svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
BASELINE = "Yb2Si2O7"


def pareto_mask(react, mism, d_react=None, d_mism=None):
    """True where no other point dominates (higher react AND lower mismatch),
    with optional tolerances that a dominator must exceed."""
    n = len(react)
    d_react = np.zeros(n) if d_react is None else d_react
    d_mism = np.zeros(n) if d_mism is None else d_mism
    keep = np.ones(n, bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            tol_r = np.hypot(d_react[i], d_react[j])
            tol_m = np.hypot(d_mism[i], d_mism[j])
            better_r = react[j] > react[i] + tol_r
            better_m = mism[j] < mism[i] - tol_m
            ge_r = react[j] >= react[i] + tol_r
            le_m = mism[j] <= mism[i] - tol_m
            if ge_r and le_m and (better_r or better_m):
                keep[i] = False
                break
    return keep


def main():
    tc = pd.read_csv(OUT / "cmas_top_candidates.csv")
    cte = pd.read_csv(OUT / "cte_modulus.csv")
    lit = pd.read_csv(HERE / "literature" / "cte_literature.csv")
    sub = pd.read_csv(HERE / "literature" / "substrate.csv")
    sic = sub[sub.material.str.startswith("SiC")].iloc[0]
    df = cte.merge(tc[["rare_earth", "formula", "apatite_dE_eV_per_atom",
                       "apatite_lo_eV_per_atom", "apatite_hi_eV_per_atom",
                       "worst_case_energy_eV_per_atom", "worst_case_proxy",
                       "patched_products"]],
                   on=["rare_earth", "formula"], how="inner")
    df = df[df.born_stable & df.apatite_dE_eV_per_atom.notna()].copy()
    lit_sigma = {(r.formula, r.space_group): r.uncertainty_1e6_per_K for r in lit.itertuples()}
    sg = df.space_group.str.split().str[0]
    # Literature first, then MACE MD (its error vs literature as sigma), then
    # the Debye-Grueneisen model (its leave-one-out error).
    has_lit = df.cte_literature_1e6.notna()
    has_md = df.get("alpha_md_1e6", pd.Series(np.nan, index=df.index)).notna() & ~has_lit
    md_cmp = OUT / "md_cte_vs_literature.csv"
    md_sigma = (float(np.sqrt((pd.read_csv(md_cmp).md_error_1e6 ** 2).mean()))
                if md_cmp.exists() else np.nan)
    df["cte_used_1e6"] = np.select([has_lit, has_md],
                                   [df.cte_literature_1e6, df.get("alpha_md_1e6")],
                                   df.alpha_cal_1e6)
    df["cte_used_sigma_1e6"] = [lit_sigma.get((f, g), np.nan) if h else (md_sigma if m else a)
                                for f, g, h, m, a in zip(df.formula, sg, has_lit, has_md,
                                                         df.alpha_sigma_1e6)]
    df["cte_source"] = np.select([has_lit, has_md], ["literature", "MACE MD"], "model")
    df["cte_used_mismatch_1e6"] = df.cte_used_1e6 - sic.cte_1e6_per_K
    df["abs_mismatch"] = df.cte_used_mismatch_1e6.abs()
    df["mismatch_sigma"] = np.hypot(df.cte_used_sigma_1e6, sic.uncertainty_1e6_per_K)
    df["react_halfwidth"] = (df.apatite_hi_eV_per_atom - df.apatite_lo_eV_per_atom).abs() / 2

    r = df.apatite_dE_eV_per_atom.values
    m = df.abs_mismatch.values
    df["pareto_nominal"] = pareto_mask(r, m)
    df["pareto_robust"] = pareto_mask(r, m, df.react_halfwidth.values,
                                      df.mismatch_sigma.values)
    df["is_baseline"] = df.formula == BASELINE
    df = df.sort_values(["pareto_nominal", "pareto_robust", "apatite_dE_eV_per_atom"],
                        ascending=[False, False, False])
    cols = ["formula", "space_group", "material_id", "apatite_dE_eV_per_atom",
            "apatite_lo_eV_per_atom", "apatite_hi_eV_per_atom",
            "worst_case_energy_eV_per_atom", "worst_case_proxy",
            "cte_used_1e6", "cte_used_sigma_1e6", "cte_source", "alpha_cal_1e6",
            "cte_literature_1e6", "cte_used_mismatch_1e6", "E_GPa", "K_GPa", "G_GPa",
            "e_above_hull", "patched_products", "pareto_nominal", "pareto_robust",
            "is_baseline"]
    df[cols].to_csv(OUT / "pareto_shortlist.csv", index=False)

    print("Nominal Pareto front:")
    print(df[df.pareto_nominal][cols[:4] + ["cte_used_1e6", "cte_source", "cte_used_mismatch_1e6"]]
          .round(3).to_string(index=False))
    print(f"\nRobust shortlist ({int(df.pareto_robust.sum())} of {len(df)} "
          f"not dominated beyond uncertainty):")
    print(", ".join(df[df.pareto_robust].formula + " (" + df[df.pareto_robust].space_group + ")"))

    # --- plot -----------------------------------------------------------
    # df was re-sorted above: take the plotted arrays from it again.
    r = df.apatite_dE_eV_per_atom.values
    m = df.abs_mismatch.values
    fig, ax = plt.subplots(figsize=(8, 6))
    yerr = np.vstack([np.abs(r - df.apatite_lo_eV_per_atom.values),
                      np.abs(df.apatite_hi_eV_per_atom.values - r)])
    color = np.where(df.pareto_nominal, "black",
                     np.where(df.pareto_robust, "#777777", "#cccccc"))
    ax.errorbar(m, r, xerr=df.mismatch_sigma, yerr=yerr, fmt="none",
                ecolor="#dddddd", elinewidth=0.8, zorder=1)
    ax.scatter(m, r, c=color, s=36, zorder=2, edgecolor="black", linewidth=0.5)
    front = df[df.pareto_nominal].sort_values("abs_mismatch")
    ax.plot(front.abs_mismatch, front.apatite_dE_eV_per_atom,
            color="black", lw=1, zorder=1)
    for row in df.itertuples():
        if row.pareto_robust or row.is_baseline:
            ax.annotate(row.formula, (row.abs_mismatch, row.apatite_dE_eV_per_atom),
                        textcoords="offset points", xytext=(4, 4), fontsize=8,
                        fontweight="bold" if row.is_baseline else "normal")
    ax.set_xlabel(r"|CTE mismatch to SiC|  ($10^{-6}$ K$^{-1}$; literature where available)")
    ax.set_ylabel("Apatite driving force, 0 K (eV/atom)\n"
                  "higher = less prone to apatite formation")
    ax.set_title("RE silicate EBC candidates: CMAS reactivity vs CTE match")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
                       [("black", "Pareto front"), ("#777777", "robust (within uncertainty)"),
                        ("#cccccc", "dominated")]], loc="upper right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"pareto_reactivity_vs_cte.{ext}", dpi=200)
    print("\nWrote pareto_shortlist.csv and pareto_reactivity_vs_cte.png/.svg")


if __name__ == "__main__":
    main()
