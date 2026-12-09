#!/usr/bin/python3
"""GRRM23/xTB adapter with an optional Cartesian dihedral bias.

Run: grrm_xtb_bias.py BASENAME. The existing grrm2xtb adapter evaluates the
unmodified GFN2-xTB surface first. BASENAME.bias.json controls the extra bias.
Python 3.6 and NumPy 1.14 compatible. All returned derivatives are atomic units.
"""

from __future__ import print_function

import datetime
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile

# These adapters manipulate small matrices; avoid BLAS startup oversubscription.
# xTB's OMP_NUM_THREADS remains under the scheduler's control.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from grrm_io import (InterfaceError, NUMBER, _float, hessian_positions,
                     serialize_hessian, RrmResult)

BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_KJ_MOL = 2625.4996394799
DEFAULT_BACKEND = "grrm2xtb"


def _read(path):
    with io.open(path, "r", encoding="utf-8", newline="") as handle:
        return handle.read()


def atomic_write(path, text):
    """Replace one file completely; never expose a partially written result."""
    path = os.path.abspath(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".bias-", dir=os.path.dirname(path))
    try:
        with io.open(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def parse_request(text, strict=True):
    """Input geometry is Angstrom; reject reduced-coordinate biased requests."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith("TASK:"):
        raise InterfaceError("Missing TASK in INP4GEN")
    task = lines[0].split(":", 1)[1].strip()
    count_index = None
    for index, line in enumerate(lines):
        match = re.match(r"\s*NACTIVEATOM\s*/\s*NATOM\s*:\s*(\d+)\s*/\s*(\d+)\s*$", line)
        if match:
            count_index = index
            nactive, natom = int(match.group(1)), int(match.group(2))
            break
    if count_index is None or natom < 4:
        raise InterfaceError("Missing or invalid NACTIVEATOM / NATOM")
    if strict and nactive != natom:
        raise InterfaceError("Dihedral bias does not support external atoms / microiteration")
    symbols, coordinates = [], []
    for line in lines[count_index + 1:count_index + 1 + natom]:
        fields = line.split()
        if len(fields) != 4:
            raise InterfaceError("Invalid input Cartesian coordinate")
        symbols.append(fields[0])
        coordinates.append([_float(value) for value in fields[1:]])
    if len(coordinates) != natom:
        raise InterfaceError("Input atom count differs from Cartesian geometry")
    frozen_line = count_index + 1 + natom
    if frozen_line >= len(lines):
        raise InterfaceError("Missing NFROZENATOM")
    match = re.match(r"\s*NFROZENATOM\s*:\s*(\d+)\s*$", lines[frozen_line])
    if not match:
        raise InterfaceError("Missing NFROZENATOM")
    if strict and int(match.group(1)) != 0:
        raise InterfaceError("Dihedral bias does not support frozen atoms")
    if strict and task not in ("ENERGY", "ENERGY and GRADIENT", "ENERGY, GRADIENT, and HESSIAN"):
        raise InterfaceError("Unsupported biased interface task: " + task)
    return {"task": task, "symbols": symbols, "coords_angstrom": np.asarray(coordinates),
            "natom": natom, "nactive": nactive, "nfrozen": int(match.group(1))}


def _load_module():
    this_directory = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(this_directory, "..", "module"))
    sys.path.insert(0, this_directory)
    import torsion_bias
    return torsion_bias


def validate_config(config, natom):
    raw_indices = config.get("indices_1based")
    if not isinstance(raw_indices, list) or len(raw_indices) != 4:
        raise InterfaceError("indices_1based must be a list of four atom numbers")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_indices):
        raise InterfaceError("Atom indices must be integers")
    if len(set(raw_indices)) != 4 or min(raw_indices) < 1 or max(raw_indices) > natom:
        raise InterfaceError("Dihedral atom indices must be four distinct in-range atoms")
    k_kj_mol = float(config["k_kj_mol"])
    target_deg = float(config["target_deg"])
    mode = config.get("mode", "cosine")
    if not math.isfinite(k_kj_mol) or k_kj_mol < 0 or not math.isfinite(target_deg):
        raise InterfaceError("Bias strength must be finite/nonnegative; target must be finite")
    if mode not in ("cosine", "harmonic"):
        raise InterfaceError("Bias mode must be cosine or harmonic")
    return [index - 1 for index in raw_indices], k_kj_mol / HARTREE_TO_KJ_MOL, math.radians(target_deg), mode


def _append_trace(basename, request, result, config, enabled, energy_bias, phi_deg):
    counter_path = basename + ".bias.counter.json"
    if os.path.exists(counter_path):
        counter = json.loads(_read(counter_path))
    else:
        counter = {"evaluation": 0, "task_counts": {}}
    counter["evaluation"] += 1
    task = request["task"]
    counter["task_counts"][task] = counter["task_counts"].get(task, 0) + 1
    record = {"evaluation": counter["evaluation"], "task_evaluation": counter["task_counts"][task],
              "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"), "task": task,
              "bias_enabled": enabled, "phi_deg": phi_deg,
              "bare_energy_hartree": result.energy, "bias_energy_hartree": energy_bias,
              "total_energy_hartree": result.energy + energy_bias,
              "indices_1based": config.get("indices_1based"),
              "target_deg": config.get("target_deg"), "k_kj_mol": config.get("k_kj_mol"),
              "mode": config.get("mode", "cosine")}
    comment = json.dumps(record, sort_keys=True, allow_nan=False)
    with io.open(basename + ".bias.trace.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(comment + "\n")
    with io.open(basename + ".bias.trace.xyz", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(str(request["natom"]) + "\n" + comment + "\n")
        for symbol, coordinate in zip(result.symbols, request["coords_angstrom"]):
            handle.write("%s %.12f %.12f %.12f\n" % (symbol, coordinate[0], coordinate[1], coordinate[2]))
    atomic_write(counter_path, json.dumps(counter, sort_keys=True) + "\n")


def run(basename, backend=None):
    config_path = basename + ".bias.json"
    config = json.loads(_read(config_path)) if os.path.exists(config_path) else {}
    if not isinstance(config, dict):
        raise InterfaceError("Bias configuration must be a JSON object")
    if "enabled" in config and not isinstance(config["enabled"], bool):
        raise InterfaceError("enabled must be a JSON boolean")
    enabled = bool(config) and config.get("enabled", True)
    request = None
    parameters = None
    if enabled:
        request = parse_request(_read(basename + "_INP4GEN.rrm"))
        parameters = validate_config(config, request["natom"])
    backend = backend or os.environ.get("GRRM_XTB_BACKEND", DEFAULT_BACKEND)
    # A callable backend can be embedded; a string selects an executable.
    exit_code = backend(basename) if callable(backend) else subprocess.call([backend, basename])
    if exit_code != 0:
        return exit_code
    output_path = basename + "_OUT4GEN.rrm"
    if not os.path.isfile(output_path):
        raise InterfaceError("grrm2xtb did not produce OUT4GEN")
    raw = _read(output_path)
    atomic_write(basename + "_OUT4GEN.unbiased.rrm", raw)
    # In the absence of a bias, diagnostics must never change backend behavior.
    try:
        if request is None:
            request = parse_request(_read(basename + "_INP4GEN.rrm"), strict=False)
        result = RrmResult(raw, request["natom"])
        if enabled:
            if result.symbols != request["symbols"] or np.max(np.abs(result.coords_angstrom - request["coords_angstrom"])) > 1.e-6:
                raise InterfaceError("Backend output geometry differs from requested geometry")
            indices, k_hartree, target_rad, mode = parameters
            torsion = _load_module()
            coords_bohr = request["coords_angstrom"] / BOHR_TO_ANGSTROM
            energy_bias, gradient_bias, hessian_bias = torsion.energy_gradient_hessian(
                coords_bohr, indices, k_hartree, target_rad, potential=mode)
            phi_deg = math.degrees(torsion.torsion_angle(coords_bohr, indices))
            task = request["task"]
            gradient = gradient_bias if "GRADIENT" in task else None
            hessian = hessian_bias if "HESSIAN" in task else None
            atomic_write(output_path, result.biased_text(energy_bias, gradient, hessian))
        else:
            energy_bias, phi_deg = 0.0, None
            if config.get("indices_1based") is not None:
                try:
                    torsion = _load_module()
                    indices = [index - 1 for index in config["indices_1based"]]
                    phi_deg = math.degrees(torsion.torsion_angle(request["coords_angstrom"] / BOHR_TO_ANGSTROM, indices))
                except (ValueError, IndexError, TypeError):
                    pass
        _append_trace(basename, request, result, config, bool(enabled), energy_bias, phi_deg)
    except Exception as error:
        if enabled:
            raise
        print("grrm_xtb_bias: diagnostic trace unavailable: " + str(error), file=sys.stderr)
    return 0


def main():
    if len(sys.argv) != 2:
        print("Usage: grrm_xtb_bias.py BASENAME", file=sys.stderr)
        return 2
    try:
        return run(sys.argv[1])
    except Exception as error:
        print("grrm_xtb_bias: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
