"""Preserve native GRRM LinkJOB text while adding requested E/G/H terms.

Observed GRRM23-3902 native Gaussian records contain CALC=ENERGY, FORCE or
FREQUENCY and the same five-column-block output matrix as the general link.
CURRENT COORDINATE is Angstrom; gradients/Hessians are atomic units.
"""
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'interface'))
from grrm_io import RrmResult, InterfaceError


class NativeRecord(RrmResult):
    def __init__(self, text):
        lines = text.splitlines()
        headers = [i for i, row in enumerate(lines) if row.strip() == 'CURRENT COORDINATE']
        if len(headers) != 1:
            raise InterfaceError('Missing or ambiguous CURRENT COORDINATE')
        count = 0
        for row in lines[headers[0]+1:]:
            if re.match(r'^\s*ENERGY\s*=', row):
                break
            fields = row.split()
            if len(fields) != 4 or re.fullmatch(r'[A-Z][a-z]?', fields[0]) is None:
                raise InterfaceError('Invalid CURRENT COORDINATE row')
            count += 1
        if count == 0:
            raise InterfaceError('No current Cartesian atoms')
        super(NativeRecord, self).__init__(text, count)
        matches = re.findall(r'^\s*CALC\s*=\s*(.*?)\s*$', text, re.M)
        if len(matches) > 1:
            raise InterfaceError('Ambiguous CALC flag')
        self.calc = matches[0].upper() if matches else None
        self.task = {'ENERGY': 'ENERGY', 'FORCE': 'ENERGY and GRADIENT',
                     'FREQUENCY': 'ENERGY, GRADIENT, and HESSIAN'}.get(self.calc)

    def biased_text(self, energy_bias, gradient_bias=None, hessian_bias=None):
        return super(NativeRecord, self).biased_text(energy_bias, gradient_bias, hessian_bias)
