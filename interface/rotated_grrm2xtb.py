#!/usr/bin/python3
"""Evaluate grrm2xtb in a fixed, proper-rotation Cartesian frame.

Coordinates are restored after the backend call. Gradients and Hessians are
transformed back to the input frame before the result is returned.
"""

from __future__ import print_function

import math
import os
import re
import subprocess
import sys

# Limit only NumPy/OpenBLAS; preserve the independent xTB OpenMP setting.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from grrm_xtb_bias import (DEFAULT_BACKEND, InterfaceError, RrmResult,
                           _read, atomic_write, parse_request)


def proper_rotation():
    """Column-vector Euler rotation Rz(43) Ry(29) Rx(17), angles in degrees."""
    x, y, z = [math.radians(angle) for angle in (17., 29., 43.)]
    rx = np.asarray([[1.,0.,0.], [0.,math.cos(x),-math.sin(x)],
                     [0.,math.sin(x),math.cos(x)]])
    ry = np.asarray([[math.cos(y),0.,math.sin(y)], [0.,1.,0.],
                     [-math.sin(y),0.,math.cos(y)]])
    rz = np.asarray([[math.cos(z),-math.sin(z),0.],
                     [math.sin(z),math.cos(z),0.], [0.,0.,1.]])
    return np.dot(rz, np.dot(ry, rx))


ROTATION = proper_rotation()


def rotated_request(text, request, rotation=ROTATION):
    lines = text.splitlines(True)
    start = next(index for index, line in enumerate(lines)
                 if re.match(r"\s*NACTIVEATOM\s*/\s*NATOM\s*:", line)) + 1
    newline = "\r\n" if "\r\n" in text else "\n"
    coordinates = np.dot(request["coords_angstrom"], rotation.T)
    lines[start:start + request["natom"]] = [
        "%s % .16f % .16f % .16f%s" % (symbol, xyz[0], xyz[1], xyz[2], newline)
        for symbol, xyz in zip(request["symbols"], coordinates)]
    return "".join(lines)


def original_frame_result(text, request, rotation=ROTATION):
    result = RrmResult(text, request["natom"])
    task = request["task"]
    gradient_delta, hessian_delta = None, None
    if "GRADIENT" in task:
        gradient_delta = np.dot(result.gradient, rotation) - result.gradient
    if "HESSIAN" in task:
        transform = np.kron(np.eye(request["natom"]), rotation)
        original_hessian = np.dot(transform.T, np.dot(result.hessian, transform))
        hessian_delta = original_hessian - result.hessian
    converted = result.biased_text(0., gradient_delta, hessian_delta)
    lines = converted.splitlines(True)
    # Keep the backend energy line byte for byte, rather than reformatting it.
    energy_index = next(index for index, line in enumerate(lines)
                        if re.match(r"\s*ENERGY\s*=", line))
    lines[energy_index] = result.lines[result.energy_index]
    coordinate_start = next(index for index, line in enumerate(lines)
                            if line.strip() == "CURRENT COORDINATE") + 1
    lines[coordinate_start:coordinate_start + request["natom"]] = [
        "%s % .12f % .12f % .12f%s" % (symbol, xyz[0], xyz[1], xyz[2], result.newline)
        for symbol, xyz in zip(request["symbols"], request["coords_angstrom"])]
    return "".join(lines)


def run(basename, backend=None):
    input_path = basename + "_INP4GEN.rrm"
    original_input = _read(input_path)
    request = parse_request(original_input, strict=True)
    backend = backend or os.environ.get("GRRM_XTB_ORIGINAL_BACKEND", DEFAULT_BACKEND)
    try:
        atomic_write(input_path, rotated_request(original_input, request))
        status = subprocess.call([backend, basename])
    finally:
        # The caller always sees its original geometry, also after backend errors.
        atomic_write(input_path, original_input)
    if status != 0:
        return status
    output_path = basename + "_OUT4GEN.rrm"
    raw = _read(output_path)
    atomic_write(basename + "_OUT4GEN.rotated.rrm", raw)
    atomic_write(output_path, original_frame_result(raw, request))
    return 0


def main():
    if len(sys.argv) != 2:
        print("Usage: rotated_grrm2xtb.py BASENAME", file=sys.stderr)
        return 2
    try:
        return run(sys.argv[1])
    except Exception as error:
        print("rotated_grrm2xtb: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
