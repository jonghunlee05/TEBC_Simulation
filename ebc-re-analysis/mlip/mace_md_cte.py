"""
mace_md_cte.py  (run in the MACE environment; GitHub Actions `mace-md` job)

Thermal expansion from MACE-MP-0 molecular dynamics. For each CTE structure
(Yb compounds excluded: MACE is unreliable for Yb, literature values are used
instead) a supercell of at least MIN_WIDTH in every direction is run in the
NPT ensemble (ASE Berendsen barostat, each Cartesian axis scaled
independently, P = 0) at each temperature in TEMPS. The mean volume over the
production window gives V(T); downstream (cte_modulus.py) the mean linear CTE
over 300-1573 K is ((V_hi / V_lo)^(1/3) - 1) / (T_hi - T_lo).

Classical MD has no zero-point motion, so it overestimates expansion well
below the Debye temperature; most of the 300-1573 K range is above it for
these silicates, so the mean value is affected less than alpha(300 K).

Work is split into (structure, temperature) pairs. Pairs already present in
the seed file (output/md_cte_raw.json, the merged results of earlier runs) are
skipped, and the rest are spread over the shards, so a run continues where
the last one stopped. One pair takes 1.5-3.7 h on a GitHub-hosted runner.

Results: one JSON per shard, holding only the pairs computed by that shard,
written after every pair.

    python mlip/mace_md_cte.py --shard 0 --nshards 36 --results mlip/md_cte_shard0.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.md.nptberendsen import Inhomogeneous_NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import FIRE
from mace.calculators import mace_mp

HERE = Path(__file__).resolve().parent
STRUCT = HERE / "structures"

TEMPS = [300.0, 1573.0]     # 900 K was run for some structures in the first run
SEED = HERE.parent / "output" / "md_cte_raw.json"
MIN_WIDTH = 9.0            # A, minimum perpendicular supercell width
MAX_ATOMS = 220
TIMESTEP_FS = 2.0
EQUIL_STEPS = 1000         # 2 ps
PROD_STEPS = 2000          # 4 ps
SAMPLE_EVERY = 10
TAU_T_FS = 100.0
TAU_P_FS = 1000.0
BULK_MODULUS_GPA = 150.0   # barostat coupling only; does not set the result


def supercell(atoms):
    heights = 1.0 / np.linalg.norm(atoms.cell.reciprocal(), axis=1)
    reps = np.maximum(1, np.ceil(MIN_WIDTH / heights)).astype(int)
    while len(atoms) * reps.prod() > MAX_ATOMS and reps.max() > 1:
        reps[np.argmax(reps)] -= 1
    return atoms.repeat(tuple(reps)), reps.tolist()


def md_volume(atoms, temp):
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp)
    Stationary(atoms)
    dyn = Inhomogeneous_NPTBerendsen(
        atoms, timestep=TIMESTEP_FS * units.fs, temperature_K=temp,
        taut=TAU_T_FS * units.fs, pressure_au=0.0, taup=TAU_P_FS * units.fs,
        compressibility_au=1.0 / (BULK_MODULUS_GPA * units.GPa))
    dyn.run(EQUIL_STEPS)
    vols, temps = [], []
    for _ in range(PROD_STEPS // SAMPLE_EVERY):
        dyn.run(SAMPLE_EVERY)
        vols.append(atoms.get_volume())
        temps.append(atoms.get_temperature())
    vols = np.array(vols)
    # Standard error with a crude 10-sample block to account for correlation.
    blocks = vols[: len(vols) // 10 * 10].reshape(-1, 10).mean(axis=1)
    return {"volume_A3": float(vols.mean()),
            "volume_sem_A3": float(blocks.std(ddof=1) / np.sqrt(len(blocks))),
            "temperature_mean_K": float(np.mean(temps))}


def shard_pairs(pairs, nsites, shard, nshards):
    """Greedy balance of (name, temp) pairs; cost ~ supercell size."""
    cost = {p: min(nsites[p[0]] * 8, MAX_ATOMS) for p in pairs}
    loads, buckets = [0.0] * nshards, [[] for _ in range(nshards)]
    for p in sorted(pairs, key=lambda p: (-cost[p], p)):
        i = loads.index(min(loads))
        buckets[i].append(p)
        loads[i] += cost[p]
    return sorted(buckets[shard])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--results", default=str(HERE / "md_cte.json"))
    ap.add_argument("--seed", default=str(SEED))
    args = ap.parse_args()
    out = Path(args.results)

    manifest = json.loads((HERE / "manifest.json").read_text())["cte"]
    names = [n for n, v in manifest.items() if v["re"] != "Yb"]
    nsites = {n: manifest[n]["nsites"] for n in names}
    seed = Path(args.seed)
    done = json.loads(seed.read_text()) if seed.exists() else {}
    results = json.loads(out.read_text()) if out.exists() else {}
    have = lambda n, k: k in done.get(n, {}).get("temps", {}) or k in results.get(n, {}).get("temps", {})
    pairs = [(n, f"{t:.0f}") for n in names for t in TEMPS if not have(n, f"{t:.0f}")]
    mine = shard_pairs(pairs, nsites, args.shard, args.nshards)
    print(f"{len(pairs)} pairs left; shard {args.shard}/{args.nshards}: {mine}", flush=True)
    if not mine:
        return

    calc = mace_mp(model="medium", device="cpu", default_dtype="float32")
    for name in sorted({n for n, _ in mine}):
        rec = results.setdefault(name, {"temps": {}})
        atoms = read(STRUCT / f"{name}.cif")
        atoms.calc = calc
        FIRE(FrechetCellFilter(atoms), logfile=None).run(fmax=0.02, steps=600)
        sc, reps = supercell(atoms)
        sc.calc = calc
        rec.update(natoms=len(sc), reps=reps, volume_0K_A3=float(sc.get_volume()))
        for key in [k for n, k in mine if n == name]:
            t0 = time.time()
            rec["temps"][key] = md_volume(sc, float(key))
            rec["temps"][key].update(seconds=round(time.time() - t0, 1), natoms=len(sc))
            out.write_text(json.dumps(results, indent=1))
            print(f"{name:40s} T={key:>5s} K  V={rec['temps'][key]['volume_A3']:.2f} A3 "
                  f"({rec['temps'][key]['seconds']} s, {len(sc)} atoms)", flush=True)


if __name__ == "__main__":
    main()
