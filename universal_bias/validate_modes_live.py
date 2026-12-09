#!/usr/bin/python3
"""Small native GRRM FREQ smoke tests for the four selectable bias modes.

Run on an allocated compute node, after configuring the selected electronic
backends. This is interface/derivative validation, not a torsional TS benchmark.
Every job uses HOOH in the gas phase and a fresh directory.
"""
from __future__ import print_function

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from universal_bias.validate_real import validate

MODES = (("harmonic", "Mode=Harmonic"),
         ("pseudohuber", "Mode=PseudoHuber Width=30"),
         ("gaussian", "Mode=Gaussian Width=30"),
         ("polynomial", "Mode=Polynomial Width=60"))
GEOMETRY = "O 0 0 -0.7\nO 0 0 0.7\nH 0.96 0 -0.95\nH 0 0.96 0.95\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Must not already exist")
    parser.add_argument("--backend", choices=("all", "xtb", "gaussian", "orca"), default="all")
    parser.add_argument("--grrm", default="GRRM23p")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = output / "inputs"
    sources.mkdir()
    cases = []
    backends = ("xtb", "gaussian", "orca") if args.backend == "all" else (args.backend,)
    for backend in backends:
        for mode, parameters in MODES:
            name = backend + "_" + mode
            if backend == "xtb":
                header = "%link=non-supported\n# FREQ\n\n0 1\n"
                options = "GauProc=1\nGauMem=300\nsublink=" + str(ROOT / "interface/rotated_grrm2xtb.py") + "\n"
            elif backend == "gaussian":
                header = "# FREQ/HF/STO-3G\n\n0 1\n"
                options = "GauProc=1\nGauMem=300\n"
            else:
                header = "%link=orca\n# FREQ\n\n0 1\n"
                options = "OrcaProc=1\n"
            source = sources / (name + ".com")
            source.write_text(header + GEOMETRY + "Options\n" + options
                              + "AddTorsionBias\nDihedral 3 1 2 4 K=20 Target=60 "
                              + parameters + "\nEND\n", encoding="utf-8")
            if backend == "orca":
                source.with_suffix(".inp").write_text(
                    "! HF STO-3G TightSCF NoUseSym @job\n%maxcore 300\n\n* xyz 0 1\n@geometry\n*\n",
                    encoding="utf-8")
            folder = output / (name + ".run")
            command = [sys.executable, str(ROOT / "universal_bias/run.py"), str(source),
                       "--workdir", str(folder), "--grrm", args.grrm,
                       "--shutdown-seconds", "600"]
            started = time.monotonic()
            with (output / (name + ".launcher.out")).open("wb") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError("GRRM failed for " + name + "; inspect " + str(folder))
            metrics = validate(folder)
            case = {"backend": backend, "mode": mode,
                    "elapsed_seconds": time.monotonic()-started,
                    "validation": metrics}
            cases.append(case)
            (output / "live_modes_validation.json").write_text(
                json.dumps({"complete": False, "cases": cases}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            print("PASSED " + name, flush=True)
    report = {"complete": True,
              "scope": "Native GRRM23 FREQ reads with independent E/G/H finite differences; gas-phase HOOH",
              "methods": {"xtb": "GFN2-xTB", "gaussian": "HF/STO-3G", "orca": "HF/STO-3G"},
              "cases": cases}
    (output / "live_modes_validation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("ALL_PASSED " + str(len(cases)), flush=True)


if __name__ == "__main__":
    main()
