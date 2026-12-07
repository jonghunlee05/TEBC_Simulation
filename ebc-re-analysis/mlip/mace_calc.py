"""
mace_calc.py  (run in the `tebc` env: needs mace-torch + ase)

Relaxes every structure written by export_structures.py with MACE-MP-0
(medium) and, for the CTE set, computes the 6x6 elastic tensor by central
finite differences of stress (+/-0.5 % strain, ions relaxed at fixed cell).

Results go to mlip/mace_results.json, written after every structure so an
interrupted run resumes where it stopped.

    python mlip/mace_calc.py            # everything
    python mlip/mace_calc.py --only phase_Yb_apatite oxide_SiO2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import FIRE
from mace.calculators import mace_mp

HERE = Path(__file__).resolve().parent
STRUCT = HERE / "structures"
RESULTS = HERE / "mace_results.json"

EV_A3_TO_GPA = 160.21766208
FMAX_RELAX = 0.02      # eV/A, cell + ions
FMAX_STRAIN = 0.02     # eV/A, ions only at fixed strained cell
MAX_STEPS = 600
STRAIN = 0.005

# Voigt order xx, yy, zz, yz, xz, xy; ASE stress uses the same order.
VOIGT_PAIRS = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def relax_cell(atoms):
    opt = FIRE(FrechetCellFilter(atoms), logfile=None)
    converged = opt.run(fmax=FMAX_RELAX, steps=MAX_STEPS)
    return bool(converged), opt.nsteps


def relax_ions(atoms):
    opt = FIRE(atoms, logfile=None)
    opt.run(fmax=FMAX_STRAIN, steps=MAX_STEPS)


def elastic_tensor(atoms, calc):
    """6x6 stiffness in GPa from central differences of relaxed stress."""
    cell0 = atoms.get_cell().array
    C = np.zeros((6, 6))
    for j, (a, b) in enumerate(VOIGT_PAIRS):
        sig = []
        for sgn in (+1, -1):
            eps = np.zeros((3, 3))
            # Voigt shear strain is engineering strain: eps_ab = gamma / 2.
            val = sgn * STRAIN
            if a == b:
                eps[a, a] = val
            else:
                eps[a, b] = eps[b, a] = val / 2
            strained = atoms.copy()
            strained.calc = calc
            strained.set_cell(cell0 @ (np.eye(3) + eps), scale_atoms=True)
            relax_ions(strained)
            # ASE stress = (1/V) dE/d(eps), tension positive, so sigma = C eps.
            sig.append(strained.get_stress(voigt=True))
        C[:, j] = (sig[0] - sig[1]) / (2 * STRAIN) * EV_A3_TO_GPA
    return 0.5 * (C + C.T)


def shard_names(names, manifest, cte_names, shard, nshards):
    """Deterministic greedy split balancing estimated cost: ~nsites^1.5 for a
    relaxation, x13 when an elastic tensor (12 strained relaxations) is added."""
    nsites = {}
    for group in ("phases", "oxides", "cte"):
        for k, v in manifest[group].items():
            nsites[k] = v["nsites"]
    cost = {n: nsites[n] ** 1.5 * (13 if n in cte_names else 1) for n in names}
    loads = [0.0] * nshards
    buckets = [[] for _ in range(nshards)]
    for n in sorted(names, key=lambda n: (-cost[n], n)):
        i = loads.index(min(loads))
        buckets[i].append(n)
        loads[i] += cost[n]
    return sorted(buckets[shard])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--prefix", nargs="*", help="only names starting with these")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--shard", type=int, default=0, help="0-based shard index")
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    results_path = Path(args.results)

    manifest = json.loads((HERE / "manifest.json").read_text())
    cte_names = set(manifest["cte"])
    names = sorted(set(manifest["phases"]) | set(manifest["oxides"]) | cte_names)
    if args.only:
        names = [n for n in names if n in args.only]
    if args.prefix:
        names = [n for n in names if n.startswith(tuple(args.prefix))]
    if args.nshards > 1:
        names = shard_names(names, manifest, cte_names, args.shard, args.nshards)
        print(f"shard {args.shard}/{args.nshards}: {len(names)} structures", flush=True)

    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    calc = mace_mp(model="medium", device="cpu", default_dtype="float64")

    for i, name in enumerate(names, 1):
        want_elastic = name in cte_names
        done = results.get(name, {})
        if done and (not want_elastic or "C_GPa" in done):
            continue
        t0 = time.time()
        atoms = read(STRUCT / f"{name}.cif")
        atoms.calc = calc
        converged, nsteps = relax_cell(atoms)
        rec = {"natoms": len(atoms),
               "energy_eV": float(atoms.get_potential_energy()),
               "energy_per_atom_eV": float(atoms.get_potential_energy() / len(atoms)),
               "volume_A3": float(atoms.get_volume()),
               "mass_amu": float(atoms.get_masses().sum()),
               "relax_converged": converged, "relax_steps": nsteps,
               "symbols": atoms.get_chemical_formula()}
        if want_elastic:
            rec["C_GPa"] = elastic_tensor(atoms, calc).round(3).tolist()
        rec["seconds"] = round(time.time() - t0, 1)
        results[name] = rec
        results_path.write_text(json.dumps(results, indent=1))
        print(f"[{i}/{len(names)}] {name:40s} {rec['energy_per_atom_eV']:.4f} eV/at "
              f"conv={converged} {rec['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
