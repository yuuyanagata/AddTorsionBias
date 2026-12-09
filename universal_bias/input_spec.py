"""Read inline external-bias settings while preserving native GRRM text.

``AddTorsionBias`` is a custom preprocessor block, NOT a native GRRM23 keyword.
The launcher removes only this block, then uses GRRM23's native SubAddExPot.
All ordinary electronic-structure/backend settings remain native GRRM input.

Grammar (headers, keys and enum values are case insensitive)::

    AddTorsionBias
    Enabled=true
    Dihedral 2 11 12 13 K=4000 Target=140 Mode=Cosine
    Dihedral 3 4 5 6 K=20 Target=-60 Mode=Harmonic
    Dihedral 3 4 5 6 K=20 Target=-60 Mode=PseudoHuber Width=30
    Dihedral 3 4 5 6 K=20 Target=-60 Mode=Gaussian Width=30
    Dihedral 3 4 5 6 K=20 Target=-60 Mode=Polynomial Width=90
    END

Enabled and Mode are optional and default to true and cosine. K is in kJ/mol,
Target in degrees, indices one based. Multiple Dihedral lines form a sum.
PseudoHuber, Gaussian and Polynomial require Width in degrees, finite and
positive; Polynomial additionally requires Width < 180. Cosine and Harmonic
reject Width so that an irrelevant setting cannot be silently ignored.
Disabled records remain present with enabled=False, for traceability; the
evaluator must skip them. An absent AddTorsionBias returns an empty list.

Python 3.6+; standard library only. This module executes no programs or shell.
"""

import math
import re


class InputSpecError(ValueError):
    """Invalid custom inline input or invalid primary GRRM geometry."""


class UnsupportedInputError(InputSpecError):
    """An input feature whose index/derivative mapping is not implemented."""


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
_COORDINATE = re.compile(r"^\s*([A-Z][a-z]?)\s+(" + _NUMBER + r")\s+(" + _NUMBER
                         + r")\s+(" + _NUMBER + r")(?:\s+([+]?[0-9]+))?\s*$")
_DIHEDRAL = re.compile(r"^Dihedral\s+([+-]?\d+)\s+([+-]?\d+)\s+([+-]?\d+)\s+([+-]?\d+)(?:\s+(.*))?$", re.I)
_KEY_VALUE = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*([^\s]+)")
_ELEMENTS = set((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split())


def _number(text, label, line_number):
    try:
        value = float(text.replace("D", "E").replace("d", "e"))
    except (ValueError, OverflowError):
        raise InputSpecError("{} must be a finite number at line {}".format(label, line_number))
    if not math.isfinite(value):
        raise InputSpecError("{} must be a finite number at line {}".format(label, line_number))
    return value


def _parameters(text, line_number):
    result = {}
    cursor = 0
    for match in _KEY_VALUE.finditer(text):
        if text[cursor:match.start()].strip():
            raise InputSpecError("Malformed Dihedral parameter at line {}".format(line_number))
        key = match.group(1).lower()
        if key not in ("k", "target", "mode", "width"):
            raise InputSpecError("Unknown Dihedral key {} at line {}".format(match.group(1), line_number))
        if key in result:
            raise InputSpecError("Duplicate Dihedral key {} at line {}".format(match.group(1), line_number))
        result[key] = match.group(2)
        cursor = match.end()
    if text[cursor:].strip():
        raise InputSpecError("Malformed Dihedral parameter at line {}".format(line_number))
    if "k" not in result or "target" not in result:
        raise InputSpecError("Dihedral requires K and Target at line {}".format(line_number))
    return result


def _read_addtorsionbias(rows):
    biases = []
    enabled = True
    enabled_seen = False
    seen_biases = set()
    for line_number, raw in rows:
        line = raw.strip()
        if not line or line.startswith(("#", "!")):
            continue
        switch = re.fullmatch(r"Enabled\s*=\s*(\S+)", line, re.I)
        if switch:
            if enabled_seen:
                raise InputSpecError("Duplicate Enabled setting at line {}".format(line_number))
            enabled_seen = True
            if switch.group(1).lower() not in ("true", "false"):
                raise InputSpecError("Enabled must be true or false at line {}".format(line_number))
            enabled = switch.group(1).lower() == "true"
            continue
        match = _DIHEDRAL.fullmatch(line)
        if match is None:
            raise InputSpecError("Unknown or malformed AddTorsionBias instruction at line {}".format(line_number))
        indices = [int(match.group(index)) for index in range(1, 5)]
        if min(indices) < 1 or len(set(indices)) != 4:
            raise InputSpecError("Dihedral indices must be four distinct positive atom numbers at line {}".format(line_number))
        parameters = _parameters(match.group(5) or "", line_number)
        strength = _number(parameters["k"], "K", line_number)
        target = _number(parameters["target"], "Target", line_number)
        if strength < 0:
            raise InputSpecError("K must be nonnegative at line {}".format(line_number))
        mode = parameters.get("mode", "cosine").lower()
        if mode not in ("cosine", "harmonic", "pseudohuber", "gaussian", "polynomial"):
            raise InputSpecError(
                "Mode must be Cosine, Harmonic, PseudoHuber, Gaussian or Polynomial at line {}".format(line_number))
        width = None
        if mode in ("pseudohuber", "gaussian", "polynomial"):
            if "width" not in parameters:
                raise InputSpecError("{} requires Width at line {}".format(mode, line_number))
            width = _number(parameters["width"], "Width", line_number)
            if width <= 0.:
                raise InputSpecError("Width must be positive at line {}".format(line_number))
            if mode == "polynomial" and width >= 180.:
                raise InputSpecError("Polynomial Width must be smaller than 180 degrees at line {}".format(line_number))
        elif "width" in parameters:
            raise InputSpecError("Width is not allowed for {} at line {}".format(mode, line_number))
        identity = (tuple(indices), strength, target, mode, width)
        if identity in seen_biases:
            raise InputSpecError("Duplicate Dihedral bias at line {}".format(line_number))
        seen_biases.add(identity)
        bias = {"indices_1based": indices, "k_kj_mol": strength,
                "target_deg": target, "mode": mode, "enabled": True}
        if width is not None:
            bias["width_deg"] = width
        biases.append(bias)
    for bias in biases:
        bias["enabled"] = enabled
    return biases


def _custom_blocks(text):
    """Remove just AddTorsionBias records, keeping every other byte/newline intact."""
    lines = text.splitlines(True)
    native = []
    payload = None
    seen = False
    start_line = None
    for line_number, raw in enumerate(lines, 1):
        line = raw.strip()
        if re.match(r"^AddBias(?:\s|=|$)", line, re.I):
            raise InputSpecError(
                "AddBias is not supported; use AddTorsionBias; update the source input (line {}).".format(line_number)
            )
        if re.match(r"^Backend(?:\s|=|$)", line, re.I):
            raise UnsupportedInputError(
                "Custom Backend blocks are not supported. Keep native Gaussian/ORCA/xTB backend settings; only AddTorsionBias is preprocessed (line {}).".format(line_number)
            )
        if payload is not None:
            if line.upper() == "END":
                biases = _read_addtorsionbias(payload)
                payload = None
                continue
            if line.lower() == "addtorsionbias":
                raise InputSpecError("Nested AddTorsionBias block at line {}".format(line_number))
            payload.append((line_number, raw))
            continue
        if line.lower() == "addtorsionbias":
            if seen:
                raise InputSpecError("Duplicate AddTorsionBias block at line {}".format(line_number))
            seen = True
            start_line = line_number
            payload = []
            continue
        if re.match(r"^AddTorsionBias(?:\s|=|$)", line, re.I):
            raise InputSpecError("AddTorsionBias must appear alone on its block header line {}".format(line_number))
        native.append(raw)
    if payload is not None:
        raise InputSpecError("AddTorsionBias block starting at line {} is missing END".format(start_line))
    return "".join(native), biases if seen else []


def _primary_geometry(native_text):
    lines = native_text.splitlines()
    route = next((index for index, line in enumerate(lines) if line.lstrip().startswith("#")), None)
    if route is None:
        raise InputSpecError("Missing native GRRM # job route")
    if route + 1 >= len(lines) or lines[route + 1].strip():
        raise InputSpecError("GRRM requires a blank line immediately after the # route")
    charge_line = route + 2
    if charge_line >= len(lines):
        raise InputSpecError("Missing charge and multiplicity after the GRRM route")
    match = re.fullmatch(r"\s*([+-]?\d+)\s+([+]?\d+)\s*", lines[charge_line])
    if match is None:
        raise InputSpecError("Expected integer charge and positive multiplicity at native line {}".format(charge_line + 1))
    charge, multiplicity = int(match.group(1)), int(match.group(2))
    if multiplicity < 1:
        raise InputSpecError("Spin multiplicity must be positive")
    # Returning only the active prefix for these cases would silently change
    # atom numbering. Explicitly reject until that mapping is implemented.
    for line_number, line in enumerate(lines, 1):
        if line.strip().lower() in ("frozen atoms", "external atoms"):
            raise UnsupportedInputError("{} requires an unimplemented derivative/atom-index mapping (native line {})".format(line.strip(), line_number))
    atoms, coordinates = [], []
    position = charge_line + 1
    while position < len(lines):
        line = lines[position]
        if line.strip().lower() in ("options", "reactant"):
            break
        coordinate = _COORDINATE.fullmatch(line)
        if coordinate is None:
            raise InputSpecError("Expected element and three finite Cartesian coordinates at native line {}".format(position + 1))
        symbol = coordinate.group(1)
        if symbol not in _ELEMENTS:
            raise InputSpecError("Unknown element {} at native line {}".format(symbol, position + 1))
        atoms.append(symbol)
        coordinates.append([_number(coordinate.group(index), "Coordinate", position + 1) for index in (2, 3, 4)])
        position += 1
    if not atoms:
        raise InputSpecError("An explicit primary Cartesian geometry is required")
    return charge, multiplicity, atoms, coordinates


def parse_input(text):
    """Return normalized inline bias settings plus otherwise exact native input.

    ``backend`` is None: electronic-structure selection stays native. Native
    Add Interaction, Reactant, Second Input and END records are preserved.
    Only the primary geometry/state is returned; the GRRM engine handles its
    native secondary structures/state blocks. Frozen/external atom layouts
    currently raise UnsupportedInputError rather than silently renumber atoms.
    """
    if not isinstance(text, str):
        raise TypeError("parse_input expects a text string")
    if "\x00" in text:
        raise InputSpecError("NUL characters are not valid GRRM input")
    native_text, biases = _custom_blocks(text)
    charge, multiplicity, symbols, coords = _primary_geometry(native_text)
    for bias in biases:
        if max(bias["indices_1based"]) > len(symbols):
            raise InputSpecError("Dihedral atom index exceeds the {} atoms in the primary geometry".format(len(symbols)))
    return {"native_text": native_text, "backend": None, "biases": biases,
            "charge": charge, "multiplicity": multiplicity, "natom": len(symbols),
            "symbols": symbols, "coords_angstrom": coords}
