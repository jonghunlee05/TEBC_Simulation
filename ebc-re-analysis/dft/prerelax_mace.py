"""
prerelax_mace.py  (MACE environment; `prep` job of ebc-dft.yml)

Relaxes every starting structure in dft/structures with MACE-MP-0 (cell and
ions) so that the DFT relaxation starts close to its minimum. The substituted
apatites start from a volume-scaled Ce apatite, which is far from relaxed.

    python dft/prerelax_mace.py            # writes dft/start/<name>.cif
"""
from __future__ import annotations

import json
from pathlib import Path

from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import FIRE
from mace.calculators import mace_mp

HERE = Path(__file__).resolve().parent
START = HERE / "start"


def main():
    START.mkdir(exist_ok=True)
    calc = mace_mp(model="medium", device="cpu", default_dtype="float64")
    log = {}
    for cif in sorted((HERE / "structures").glob("*.cif")):
        atoms = read(cif)
        v0 = atoms.get_volume()
        atoms.calc = calc
        opt = FIRE(FrechetCellFilter(atoms), logfile=None)
        ok = opt.run(fmax=0.02, steps=1500)
        write(START / cif.name, atoms)
        log[cif.stem] = {"converged": bool(ok), "steps": opt.nsteps,
                         "volume_start_A3": v0, "volume_mace_A3": atoms.get_volume()}
        print(f"{cif.stem:16s} {len(atoms):3d} atoms  V {v0:7.1f} -> {atoms.get_volume():7.1f} A3 "
              f"({opt.nsteps} steps, converged={ok})", flush=True)
    (START / "prerelax_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
