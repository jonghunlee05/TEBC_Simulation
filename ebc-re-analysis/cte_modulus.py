"""
cte_modulus.py

Elastic moduli and an estimated mean CTE (RT -> 1300 C) for the stable,
insulating screening candidates, from MACE-MP-0 elastic tensors
(mlip/mace_calc.py). MP has DFT elastic tensors for only 7 of the 95
candidates; those 7 are used to check MACE.

CTE model (Debye-Grueneisen, isotropic polycrystal):
    gamma   = 1.5 (1 + nu) / (2 - 3 nu)              Belomestnykh & Tesleva (2004)
    theta_D from the mean sound velocity of K_VRH, G_VRH and the density
    alpha(T) = gamma * C_V,Debye(T) / (3 K V_atom)
    alpha_mean = <alpha(T)> over 298-1573 K (= secant CTE over that range)
The raw model omits anisotropy and anharmonicity beyond gamma, so it is
calibrated with a single scale factor against literature CTEs
(literature/cte_literature.csv). Leave-one-out error is reported as the
CTE uncertainty.

Outputs (output/):
    cte_modulus.csv          per compound: C-derived K, G, E, nu, theta_D, gamma,
                             alpha_raw, alpha_cal +/- sigma, mismatch to SiC
    elastic_mace_vs_mp.csv   MACE vs MP DFT K and G for the 7 overlapping compounds
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
MLIP = HERE / "mlip"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
LIT = HERE / "literature"

KB = 1.380649e-23
HBAR = 1.054571817e-34
AMU = 1.66053906660e-27
T_LO, T_HI = 298.0, 1573.0


def load_mace():
    out = {}
    for f in sorted(MLIP.glob("mace_results*.json")):
        out.update(json.loads(f.read_text()))
    return out


def vrh(C):
    C = np.asarray(C)
    S = np.linalg.inv(C)
    kv = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[1, 2] + C[0, 2])) / 9
    kr = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[1, 2] + S[0, 2]))
    gv = (C[0, 0] + C[1, 1] + C[2, 2] - C[0, 1] - C[1, 2] - C[0, 2]
          + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    gr = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[1, 2] + S[0, 2])
               + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    return (kv + kr) / 2, (gv + gr) / 2, bool(np.all(np.linalg.eigvalsh(C) > 0))


def debye_cv_per_atom(T, theta):
    """Debye heat capacity per atom, J/K."""
    x = theta / T
    integral, _ = quad(lambda t: t ** 4 * np.exp(t) / np.expm1(t) ** 2, 0, x)
    return 9 * KB * integral / x ** 3


def cte_raw(K_gpa, G_gpa, volume_A3, natoms, mass_amu):
    K, G = K_gpa * 1e9, G_gpa * 1e9
    V = volume_A3 * 1e-30
    rho = mass_amu * AMU / V
    nu = (3 * K - 2 * G) / (2 * (3 * K + G))
    vl, vt = np.sqrt((K + 4 * G / 3) / rho), np.sqrt(G / rho)
    vm = ((2 / vt ** 3 + 1 / vl ** 3) / 3) ** (-1 / 3)
    theta = HBAR / KB * (6 * np.pi ** 2 * natoms / V) ** (1 / 3) * vm
    gamma = 1.5 * (1 + nu) / (2 - 3 * nu)
    v_atom = V / natoms
    temps = np.linspace(T_LO, T_HI, 60)
    alpha = [gamma * debye_cv_per_atom(T, theta) / (3 * K * v_atom) for T in temps]
    return {"nu": nu, "theta_D_K": theta, "gamma": gamma,
            "density_g_cm3": rho / 1000, "alpha_raw_1e6": float(np.mean(alpha)) * 1e6}


def mp_elastic(material_ids):
    from mp_api.client import MPRester
    with MPRester(os.environ["MP_API_KEY"]) as m:
        docs = m.materials.elasticity.search(
            material_ids=material_ids, fields=["material_id", "bulk_modulus", "shear_modulus"])
    return {str(d.material_id): (d.bulk_modulus.vrh, d.shear_modulus.vrh) for d in docs}


MD_RAW = OUT / "md_cte_raw.json"


def load_md():
    """Merge MD volumes: the committed results of earlier runs
    (output/md_cte_raw.json) plus this run's shard files. Every temperature
    record carries its supercell size, so the merged file is rewritten with
    the new pairs and can seed the next run."""
    out = json.loads(MD_RAW.read_text()) if MD_RAW.exists() else {}
    for rec in out.values():
        for t in rec["temps"].values():
            t.setdefault("natoms", rec.get("natoms"))
    for f in sorted(MLIP.glob("md_cte*.json")):
        for name, rec in json.loads(f.read_text()).items():
            for t in rec["temps"].values():
                t.setdefault("natoms", rec.get("natoms"))
            dst = out.setdefault(name, {"temps": {}})
            dst["temps"].update(rec["temps"])
            dst.update({k: v for k, v in rec.items() if k != "temps"})
    if out:
        MD_RAW.write_text(json.dumps(dict(sorted(out.items())), indent=1))
    return out


def add_md_cte(df):
    """Mean linear CTE (300 -> 1573 K) from MACE NPT volumes, if available.
    Writes output/md_cte_vs_literature.csv for compounds with a literature value."""
    md = load_md()
    a, s = [], []
    for name in df.name:
        t = md.get(name, {}).get("temps", {})
        if "300" in t and "1573" in t:
            # per atom, in case the two temperatures used different supercells
            n1, n2 = t["300"]["natoms"], t["1573"]["natoms"]
            v1, v2 = t["300"]["volume_A3"] / n1, t["1573"]["volume_A3"] / n2
            e1, e2 = t["300"]["volume_sem_A3"] / n1, t["1573"]["volume_sem_A3"] / n2
            alpha = ((v2 / v1) ** (1 / 3) - 1) / (1573 - 300)
            # d alpha / d ln V terms, combined in quadrature
            sig = (v2 / v1) ** (1 / 3) / 3 * np.hypot(e1 / v1, e2 / v2) / (1573 - 300)
            a.append(alpha * 1e6)
            s.append(sig * 1e6)
        else:
            a.append(np.nan)
            s.append(np.nan)
    df["alpha_md_1e6"], df["alpha_md_sem_1e6"] = a, s
    n = int(np.isfinite(df.alpha_md_1e6).sum())
    if n:
        cmp_ = df[df.cte_literature_1e6.notna() & df.alpha_md_1e6.notna()]
        cmp_ = cmp_[["formula", "space_group", "cte_literature_1e6", "alpha_md_1e6",
                     "alpha_md_sem_1e6", "alpha_cal_1e6"]].copy()
        cmp_["md_error_1e6"] = cmp_.alpha_md_1e6 - cmp_.cte_literature_1e6
        cmp_.to_csv(OUT / "md_cte_vs_literature.csv", index=False)
        print(f"\nMACE MD CTE for {n} compounds; vs literature ({len(cmp_)}): "
              f"RMSE {np.sqrt((cmp_.md_error_1e6 ** 2).mean()):.2f} e-6/K")
        print(cmp_.round(2).to_string(index=False))
    else:
        print("\nNo MACE MD CTE results (run the workflow with run_md=true)")
    return df


def main():
    manifest = json.loads((MLIP / "manifest.json").read_text())["cte"]
    mace = load_mace()
    sub = pd.read_csv(LIT / "substrate.csv")
    a_sic = float(sub.loc[sub.material.str.startswith("SiC"), "cte_1e6_per_K"].iloc[0])
    s_sic = float(sub.loc[sub.material.str.startswith("SiC"), "uncertainty_1e6_per_K"].iloc[0])

    rows = []
    for name, info in manifest.items():
        rec = mace.get(name, {})
        if "C_GPa" not in rec:
            print(f"  [skip] {name}: no MACE elastic tensor yet")
            continue
        K, G, stable = vrh(rec["C_GPa"])
        row = {"name": name, "material_id": info["material_id"], "formula": info["formula"],
               "rare_earth": info["re"], "space_group": info["space_group"],
               "e_above_hull": info["e_above_hull"], "K_GPa": K, "G_GPa": G,
               "E_GPa": 9 * K * G / (3 * K + G), "born_stable": stable}
        row.update(cte_raw(K, G, rec["volume_A3"], rec["natoms"], rec["mass_amu"]))
        rows.append(row)
    df = pd.DataFrame(rows)

    # --- MACE vs MP DFT elastic check -----------------------------------
    ref = mp_elastic([m for m in df.material_id if m.startswith("mp-")])
    chk = df[df.material_id.isin(ref)].copy()
    chk["K_mp_GPa"] = chk.material_id.map(lambda m: ref[m][0])
    chk["G_mp_GPa"] = chk.material_id.map(lambda m: ref[m][1])
    chk["K_err_pct"] = 100 * (chk.K_GPa / chk.K_mp_GPa - 1)
    chk["G_err_pct"] = 100 * (chk.G_GPa / chk.G_mp_GPa - 1)
    chk[["material_id", "formula", "K_GPa", "K_mp_GPa", "K_err_pct",
         "G_GPa", "G_mp_GPa", "G_err_pct"]].to_csv(OUT / "elastic_mace_vs_mp.csv", index=False)
    print(f"MACE vs MP DFT elastic ({len(chk)} compounds): "
          f"K MAE {chk.K_err_pct.abs().mean():.1f} %, G MAE {chk.G_err_pct.abs().mean():.1f} %")
    print(chk[["formula", "K_GPa", "K_mp_GPa", "G_GPa", "G_mp_GPa"]].round(1).to_string(index=False))

    # --- calibrate CTE against literature --------------------------------
    lit = (pd.read_csv(LIT / "cte_literature.csv")
           .rename(columns={"space_group": "lit_space_group"}))
    df["sg_short"] = df.space_group.str.split().str[0]
    cal = lit.merge(df, left_on=["formula", "lit_space_group"],
                    right_on=["formula", "sg_short"], how="inner")
    x, y, w = cal.alpha_raw_1e6.values, cal.cte_1e6_per_K.values, 1 / cal.uncertainty_1e6_per_K.values ** 2
    scale = float(np.sum(w * x * y) / np.sum(w * x * x))
    loo = []
    for i in range(len(cal)):
        m = np.arange(len(cal)) != i
        s_i = np.sum(w[m] * x[m] * y[m]) / np.sum(w[m] * x[m] ** 2)
        loo.append(s_i * x[i] - y[i])
    loo = np.array(loo)
    sigma_cte = float(np.sqrt(np.mean(loo ** 2)))
    from scipy.stats import spearmanr, pearsonr
    r_p = pearsonr(x, y)[0] if len(cal) > 2 else np.nan
    r_s = spearmanr(x, y)[0] if len(cal) > 2 else np.nan
    cal["alpha_cal_1e6"] = scale * x
    cal["loo_residual_1e6"] = loo
    cal[["formula", "space_group", "cte_1e6_per_K", "alpha_raw_1e6", "alpha_cal_1e6",
         "loo_residual_1e6", "reference"]].to_csv(OUT / "cte_calibration.csv", index=False)
    print(f"\nCTE calibration on {len(cal)} literature anchors: scale = {scale:.3f}, "
          f"LOO RMSE = {sigma_cte:.2f} e-6/K, Pearson r = {r_p:.2f}, Spearman = {r_s:.2f}")
    print(cal[["formula", "space_group", "cte_1e6_per_K", "alpha_raw_1e6",
               "alpha_cal_1e6", "loo_residual_1e6"]].round(2).to_string(index=False))

    df["alpha_cal_1e6"] = scale * df.alpha_raw_1e6
    df["alpha_sigma_1e6"] = sigma_cte
    df["cte_mismatch_SiC_1e6"] = df.alpha_cal_1e6 - a_sic
    df["cte_mismatch_sigma_1e6"] = np.hypot(sigma_cte, s_sic)
    lit_map = {(r.formula, r.lit_space_group): r.cte_1e6_per_K for r in lit.itertuples()}
    df["cte_literature_1e6"] = [lit_map.get((f, s)) for f, s in zip(df.formula, df.sg_short)]
    df = add_md_cte(df)
    df = df.drop(columns="sg_short").sort_values("cte_mismatch_SiC_1e6", key=abs)
    df.to_csv(OUT / "cte_modulus.csv", index=False)
    print(f"\nWrote {len(df)} compounds to cte_modulus.csv (SiC alpha = {a_sic} e-6/K)")
    print(df[["formula", "space_group", "K_GPa", "E_GPa", "alpha_cal_1e6",
              "cte_literature_1e6", "cte_mismatch_SiC_1e6"]].round(2).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
