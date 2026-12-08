"""
run_qe.py  (DFT jobs of ebc-dft.yml)

Quantum ESPRESSO (pw.x) relaxation of one structure, resumable across
GitHub Actions jobs, which stop at 6 h.

Settings
  * PBE, PseudoDojo norm-conserving pseudopotentials (nc-sr-04, standard).
    Lu and Yb use the PseudoDojo "3plus" set: trivalent ion with the 4f
    shell frozen in the core, so the partly filled Yb 4f13 shell, which
    standard DFT handles badly, never enters the calculation. Sc and Y have
    no 4f electrons. All four rare earths carry 11 valence electrons.
  * ecutwfc 90 Ry (ecutrho 360), k-point spacing <= 0.35 1/A, non-spin-
    polarised (all phases are closed-shell insulators with 4f in core).
  * vc-relax (cell and ions; BFGS), then pw.x's own final scf in the
    relaxed cell. The final scf energy is the one used.

Resuming: pw.x stops itself after MAX_SECONDS. The last geometry and energy
are saved to the state file; the next job restarts vc-relax from there.
The state of earlier jobs is read from --state-dir and from the committed
seed output/dft_raw.json; the record with the most ionic steps wins.

    python dft/run_qe.py --name apatite_Sc --pass 1 --state-dir dft/state --out dft/state/apatite_Sc_p1.json
    python dft/run_qe.py --smoke              # SiO2 scf, low cutoff: checks the install
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

HERE = Path(__file__).resolve().parent
SEED = HERE.parent / "output" / "dft_raw.json"
PSEUDO_DIR = HERE / "pseudo"
RY_EV = 13.605693122994

ECUTWFC = 90.0
KSPACING = 0.35            # 1/A, 2*pi included
MAX_SECONDS = 19000        # pw.x stops itself; job limit is 350 min
PSEUDO = {el: f"{el}.upf" for el in ("O", "Si", "Ca", "Sc", "Y", "Lu", "Yb")}


def kgrid(atoms, spacing):
    rec = 2 * math.pi * np.linalg.norm(atoms.cell.reciprocal(), axis=1)
    return tuple(int(max(1, math.ceil(r / spacing))) for r in rec)


def load_state(name, state_dir):
    """Best known record for `name`: seed plus any state files."""
    cands = []
    if SEED.exists():
        rec = json.loads(SEED.read_text()).get(name)
        if rec:
            cands.append(rec)
    if state_dir and Path(state_dir).exists():
        for f in Path(state_dir).glob("*.json"):
            rec = json.loads(f.read_text()).get(name)
            if rec:
                cands.append(rec)
    if not cands:
        return None
    return max(cands, key=lambda r: (r.get("converged", False), r.get("ionic_steps_total", 0)))


def atoms_to_dict(atoms):
    return {"symbols": atoms.get_chemical_symbols(), "cell": atoms.cell.array.tolist(),
            "positions": atoms.positions.tolist()}


def dict_to_atoms(d):
    return Atoms(d["symbols"], positions=d["positions"], cell=d["cell"], pbc=True)


def run_pw(atoms, calculation, workdir, ecut, max_seconds):
    workdir.mkdir(parents=True, exist_ok=True)
    input_data = {
        "control": {"calculation": calculation, "prefix": "pw", "outdir": str(workdir / "tmp"),
                    "pseudo_dir": str(PSEUDO_DIR), "tprnfor": True, "tstress": True,
                    "max_seconds": max_seconds, "etot_conv_thr": 1e-5, "forc_conv_thr": 1e-3,
                    "disk_io": "low"},
        "system": {"ecutwfc": ecut, "ecutrho": 4 * ecut, "occupations": "fixed"},
        "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.4},
        "ions": {"ion_dynamics": "bfgs"},
        "cell": {"cell_dynamics": "bfgs", "press_conv_thr": 0.5, "cell_dofree": "all"},
    }
    if calculation == "scf":
        input_data.pop("ions"), input_data.pop("cell")
    pseudos = {el: PSEUDO[el] for el in set(atoms.get_chemical_symbols())}
    kpts = kgrid(atoms, KSPACING)
    pin, pout = workdir / "pw.in", workdir / "pw.out"
    write(pin, atoms, format="espresso-in", input_data=input_data,
          pseudopotentials=pseudos, kpts=kpts)
    nproc = os.cpu_count() or 1
    cmd = ["mpirun", "--oversubscribe", "-np", str(nproc), "pw.x", "-in", str(pin)]
    print(" ".join(cmd), f"k-points {kpts}", flush=True)
    t0 = time.time()
    with pout.open("w") as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                       env={**os.environ, "OMP_NUM_THREADS": "1"}, check=False)
    text = pout.read_text(errors="replace")
    energies = [float(x) * RY_EV for x in
                re.findall(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", text, re.M)]
    if calculation == "scf":
        converged = "convergence has been achieved" in text and "JOB DONE" in text
    else:
        converged = "End final coordinates" in text and "JOB DONE" in text
    try:
        last = read(pout, format="espresso-out", index=-1)
        last = Atoms(last.get_chemical_symbols(), positions=last.positions,
                     cell=last.cell, pbc=True)
    except Exception:
        last = None
    return {"energies_eV": energies, "converged": converged, "atoms": last,
            "seconds": round(time.time() - t0, 1), "kpts": kpts, "out": pout,
            "tail": text[-3000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--pass", dest="pass_", type=int, default=1)
    ap.add_argument("--state-dir")
    ap.add_argument("--out")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        atoms = read(HERE / "structures" / "SiO2.cif")
        r = run_pw(atoms, "scf", HERE / "work" / "smoke", 50.0, 3000)
        print(r["tail"])
        print(f"smoke: converged={r['converged']} E={r['energies_eV'][-1:]} eV "
              f"({r['seconds']} s)")
        raise SystemExit(0 if r["converged"] else 1)

    name = args.name
    state = load_state(name, args.state_dir)
    if state and state.get("converged"):
        print(f"{name}: already converged ({state['ionic_steps_total']} ionic steps)")
        return
    if state and state.get("atoms"):
        atoms = dict_to_atoms(state["atoms"])
        print(f"{name}: resuming from pass {state.get('pass')} "
              f"({state.get('ionic_steps_total', 0)} ionic steps so far)")
    else:
        atoms = read(HERE / "start" / f"{name}.cif")
        print(f"{name}: starting from the MACE pre-relaxed structure")

    r = run_pw(atoms, "vc-relax", HERE / "work" / name, ECUTWFC, MAX_SECONDS)
    prev = state.get("ionic_steps_total", 0) if state else 0
    n_new = len(r["energies_eV"])
    final = r["atoms"] if r["atoms"] is not None else atoms
    rec = {"name": name, "pass": args.pass_, "converged": r["converged"],
           "natoms": len(final), "energy_eV": (r["energies_eV"][-1] if r["energies_eV"]
                                               else (state or {}).get("energy_eV")),
           "volume_A3": final.get_volume(), "ionic_steps_total": prev + n_new,
           "seconds_total": (state or {}).get("seconds_total", 0) + r["seconds"],
           "kpts": list(r["kpts"]), "ecutwfc_Ry": ECUTWFC, "atoms": atoms_to_dict(final)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({name: rec}, indent=1))
    with r["out"].open("rb") as src, gzip.open(out.with_suffix(".out.gz"), "wb") as dst:
        shutil.copyfileobj(src, dst)
    print(r["tail"][-1500:])
    print(f"{name}: pass {args.pass_}, {n_new} new ionic steps, converged={r['converged']}, "
          f"E={rec['energy_eV']} eV, V={rec['volume_A3']:.1f} A3, {r['seconds']} s")


if __name__ == "__main__":
    main()
