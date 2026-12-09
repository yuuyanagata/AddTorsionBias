"""Shared GRRM result serialization, independent of electronic backend.

Coordinates Angstrom; energy/Cartesian derivatives atomic units. The lower
triangle uses GRRM five-column blocks, not ordinary rowwise packing.
"""
import math
import re
import numpy as np

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"

class InterfaceError(ValueError):
    pass

def _float(token):
    result = float(token.replace("D", "E").replace("d", "e"))
    if not math.isfinite(result):
        raise InterfaceError("Nonfinite number in GRRM interface output")
    return result

def hessian_positions(dimension, block_width=5):
    """grrm2xtb_cpp uses five-column lower-triangle blocks (Fortran format)."""
    for block_start in range(0, dimension, block_width):
        for row in range(block_start, dimension):
            yield [(row, column) for column in
                   range(block_start, min(block_start + block_width, row + 1))]

def serialize_hessian(matrix, newline="\n"):
    dimension = matrix.shape[0]
    return ["".join("%16.9E" % matrix[row, column] for row, column in positions) + newline
            for positions in hessian_positions(dimension)]

class RrmResult(object):
    """Parse known numerical sections while retaining every other original byte."""

    def __init__(self, text, natom):
        self.text = text
        self.lines = text.splitlines(True)
        self.natom = natom
        self.dimension = 3 * natom
        self.newline = "\r\n" if "\r\n" in text else "\n"
        self.energy_index = self._find(r"^\s*ENERGY\s*=")
        energy_match = re.search(r"(ENERGY\s*=\s*)(" + NUMBER + r")", self.lines[self.energy_index])
        if energy_match is None:
            raise InterfaceError("Invalid ENERGY line")
        self.energy_span = energy_match.span(2)
        self.energy = _float(energy_match.group(2))
        coordinate_index = self._find(r"^\s*CURRENT COORDINATE\s*$")
        self.symbols, coordinates = [], []
        for line in self.lines[coordinate_index + 1:coordinate_index + 1 + natom]:
            fields = line.split()
            if len(fields) != 4:
                raise InterfaceError("Invalid output Cartesian coordinate")
            self.symbols.append(fields[0])
            coordinates.append([_float(value) for value in fields[1:]])
        self.coords_angstrom = np.asarray(coordinates)
        if self.coords_angstrom.shape != (natom, 3):
            raise InterfaceError("Wrong output coordinate dimensions")
        self.gradient_start = self._find(r"^\s*GRADIENT\s*$") + 1
        self.gradient_end = self._find(r"^\s*DIPOLE\s*=")
        gradient_tokens = self._tokens(self.gradient_start, self.gradient_end)
        if len(gradient_tokens) != self.dimension:
            raise InterfaceError("Wrong output gradient dimensions")
        self.gradient = np.asarray(gradient_tokens).reshape(natom, 3)
        self.hessian_start = self._find(r"^\s*HESSIAN\s*$") + 1
        self.hessian_end = self._find(r"^\s*DIPOLE DERIVATIVES\s*$")
        # Fixed-width fields may touch when a negative scientific value uses all
        # sixteen columns. Numeric tokenization therefore cannot rely on spaces.
        numeric_rows = []
        for line in self.lines[self.hessian_start:self.hessian_end]:
            if line.strip():
                if re.sub(NUMBER, "", line).strip():
                    raise InterfaceError("Invalid numeric Hessian row")
                numeric_rows.append(re.findall(NUMBER, line))
        positions = list(hessian_positions(self.dimension))
        if len(numeric_rows) != len(positions):
            raise InterfaceError("Wrong Hessian row count; expected five-column blocks")
        self.hessian = np.zeros((self.dimension, self.dimension))
        for values, components in zip(numeric_rows, positions):
            if len(values) != len(components):
                raise InterfaceError("Wrong Hessian block width")
            for value, (row, column) in zip(values, components):
                self.hessian[row, column] = self.hessian[column, row] = _float(value)

    def _find(self, expression):
        matches = [index for index, line in enumerate(self.lines)
                   if re.match(expression, line.rstrip("\r\n"))]
        if len(matches) != 1:
            raise InterfaceError("Missing or ambiguous GRRM section: " + expression)
        return matches[0]

    def _tokens(self, first, last):
        return [_float(value) for line in self.lines[first:last] for value in line.split()]

    def biased_text(self, energy_bias, gradient_bias=None, hessian_bias=None):
        if not math.isfinite(energy_bias):
            raise InterfaceError("Nonfinite dihedral bias energy")
        lines = list(self.lines)
        start, end = self.energy_span
        old_energy_line = lines[self.energy_index]
        lines[self.energy_index] = (old_energy_line[:start] + "%.16E" % (self.energy + energy_bias)
                                    + old_energy_line[end:])
        replacements = []
        if gradient_bias is not None:
            gradient_bias = np.asarray(gradient_bias)
            if gradient_bias.shape != self.gradient.shape or not np.isfinite(gradient_bias).all():
                raise InterfaceError("Invalid dihedral bias gradient")
            gradient = self.gradient + gradient_bias
            replacements.append((self.gradient_start, self.gradient_end,
                                 ["%.16E" % value + self.newline for value in gradient.reshape(-1)]))
        if hessian_bias is not None:
            hessian_bias = np.asarray(hessian_bias)
            if hessian_bias.shape != self.hessian.shape or not np.isfinite(hessian_bias).all():
                raise InterfaceError("Invalid dihedral bias Hessian")
            if np.max(np.abs(hessian_bias - hessian_bias.T)) > 1.e-10:
                raise InterfaceError("Dihedral bias Hessian is not symmetric")
            replacements.append((self.hessian_start, self.hessian_end,
                                 serialize_hessian(self.hessian + hessian_bias, self.newline)))
        for first, last, replacement in sorted(replacements, reverse=True):
            lines[first:last] = replacement
        return "".join(lines)
