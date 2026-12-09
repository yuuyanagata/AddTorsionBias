#!/usr/bin/python3
"""Validate actual GRRM-native bias callbacks using independent differences."""
from __future__ import print_function
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from universal_bias.native_io import NativeRecord

BOHR = .529177210903
HA_KJ = 2625.4996394799
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?'


def require(condition, message):
    # Validation must not silently disappear when Python is run with -O.
    if not condition:
        raise ValueError(message)


def _one_match(pattern, text, label):
    matches = list(re.finditer(pattern, text, re.M))
    require(len(matches) == 1, 'Missing or ambiguous '+label+' while masking native record')
    return matches[0]


def mask_permitted_calculation_fields(text, calc):
    """Mask requested numeric payloads while preserving all unrelated bytes.

    NativeRecord separately validates the derivative payloads as finite numeric
    arrays with exact dimensions. Formatting inside a requested derivative block
    may change, but headings, property fields, coordinates, header metadata and
    all unrequested derivative blocks must remain byte-for-byte identical.
    """
    require(calc in ('ENERGY', 'FORCE', 'FREQUENCY'), 'Unknown native CALC while masking')
    energy = _one_match(r'^[ \t]*ENERGY[ \t]*=[ \t]*('+NUMBER+r')',text,'ENERGY')
    spans = [(energy.start(1),energy.end(1),'<ENERGY_VALUE>')]
    if calc in ('FORCE','FREQUENCY'):
        start = _one_match(r'^[ \t]*GRADIENT[ \t]*\r?\n',text,'GRADIENT')
        end = _one_match(r'^[ \t]*DIPOLE[ \t]*=',text,'DIPOLE')
        require(end.start() >= start.end(), 'Invalid GRADIENT section ordering')
        spans.append((start.end(),end.start(),'<GRADIENT_VALUES>\n'))
    if calc == 'FREQUENCY':
        start = _one_match(r'^[ \t]*HESSIAN[ \t]*\r?\n',text,'HESSIAN')
        end = _one_match(r'^[ \t]*DIPOLE DERIVATIVES[ \t]*\r?\n',text,'DIPOLE DERIVATIVES')
        require(end.start() >= start.end(), 'Invalid HESSIAN section ordering')
        spans.append((start.end(),end.start(),'<HESSIAN_VALUES>\n'))
    for first,last,replacement in sorted(spans,reverse=True):
        text = text[:first]+replacement+text[last:]
    return text


def independent_energy(xyz, terms):
    total = 0.
    for term in terms:
        a, b, c, d = xyz[np.asarray(term['indices_1based'])-1]
        axis = c-b
        axis = axis/np.linalg.norm(axis)
        v, w = a-b, d-c
        v = v-np.dot(v, axis)*axis
        w = w-np.dot(w, axis)*axis
        phi = math.atan2(np.dot(axis, np.cross(v, w)), np.dot(v, w))
        delta = math.atan2(math.sin(phi-math.radians(term['target_deg'])),
                           math.cos(phi-math.radians(term['target_deg'])))
        strength = term['k_kj_mol']/HA_KJ
        mode = term['mode']
        if mode == 'cosine':
            value = 1-math.cos(delta)
        elif mode == 'harmonic':
            value = .5*delta*delta
        elif mode == 'pseudohuber':
            width = math.radians(term['width_deg'])
            # Rationalized form avoids subtracting two nearly equal roots.
            value = delta*delta/(math.hypot(delta,width)+width)
        elif mode == 'gaussian':
            width = math.radians(term['width_deg'])
            # Independent direct-image reference. Validation is deliberately
            # separate from the production evaluator and its tail algorithm.
            # For very broad hills use the Poisson representation instead.
            if width <= 10.:
                image_count = max(2,int(math.ceil(12.*width/(2.*math.pi)))+1)
                value = math.fsum(math.exp(-.5*((delta+2.*math.pi*m)/width)**2)
                                  for m in range(-image_count,image_count+1))
            else:
                value = width/math.sqrt(2.*math.pi) * (1. + 2.*math.fsum(
                    math.exp(-.5*width*n*width*n)*math.cos(n*delta)
                    for n in range(1,5)))
        elif mode == 'polynomial':
            width = math.radians(term['width_deg'])
            value = max(0.,1.-(delta/width)**2)**3 if abs(delta) < width else 0.
        else:
            raise ValueError('Unknown bias mode in native callback trace: '+str(mode))
        total += strength*value
    require(math.isfinite(total), 'Nonfinite independent bias energy')
    return total


def validate(directory):
    folder = Path(directory).resolve()
    manifests = list(folder.glob('*.prepare.json'))
    if len(manifests) != 1:
        raise ValueError('Expected exactly one preparation manifest: '+str(folder))
    manifest = json.loads(manifests[0].read_text(encoding='utf-8'))
    base = manifest['basename']
    text = (folder/(base+'.log')).read_text(encoding='utf-8', errors='replace')
    if not (folder/(base+'_message_END.rrm')).exists() or 'Normal termination of the GRRM Program' not in text:
        raise ValueError('GRRM did not finish normally: '+str(folder))
    require(not list(folder.glob(base+'_message_*ERROR.rrm')), 'GRRM error marker is present: '+str(folder))
    state_folder = folder/(base+'.bias_state')
    states = list(state_folder.glob('*.json'))
    checked = []
    for state_path in states:
        state = json.loads(state_path.read_text(encoding='utf-8'))
        raw_bytes = (state_folder/state['raw_snapshot']).read_bytes()
        require(hashlib.sha256(raw_bytes).hexdigest() == state['raw_sha256'], 'Raw native snapshot SHA256 mismatch')
        raw = NativeRecord(raw_bytes.decode('utf-8'))
        current_path = folder/Path(state['intermediate']).name
        current_bytes = current_path.read_bytes()
        require(hashlib.sha256(current_bytes).hexdigest() == state['biased_sha256'], 'Modified native payload SHA256 mismatch')
        current = NativeRecord(current_bytes.decode('utf-8'))
        trace_path = state_path.with_suffix('.trace.jsonl')
        trace = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines() if line.strip()][-1]
        require(trace.get('raw_sha256') == state['raw_sha256'], 'Latest trace does not match raw native snapshot')
        require(trace.get('biased_sha256') == state['biased_sha256'], 'Latest trace does not match modified native payload')
        require(trace.get('calc') == raw.calc == current.calc, 'Native CALC differs between raw, modified or trace')
        require(trace.get('status') in ('applied','disabled'), 'Unexpected native callback trace status')
        require(mask_permitted_calculation_fields(raw.text,raw.calc) ==
                mask_permitted_calculation_fields(current.text,raw.calc),
                'Unrelated native field or unrequested derivative payload changed')
        terms = trace['terms']
        xyz = raw.coords_angstrom/BOHR
        expected_energy = independent_energy(xyz, terms)
        energy_error = abs((current.energy-raw.energy)-expected_energy)
        gradient = np.zeros_like(xyz)
        step = 1e-5
        for i in range(xyz.size):
            plus, minus = xyz.copy(), xyz.copy()
            plus.flat[i] += step
            minus.flat[i] -= step
            gradient.flat[i] = (independent_energy(plus, terms)-independent_energy(minus, terms))/(2*step)
        gradient_error = float(np.max(np.abs(current.gradient-raw.gradient-gradient))) if raw.calc in ('FORCE', 'FREQUENCY') else 0.
        hessian_error = None
        if raw.calc == 'FREQUENCY':
            expected = np.zeros_like(raw.hessian)
            step = 2e-4
            for a in range(xyz.size):
                for b in range(a+1):
                    pp, pm, mp, mm = [xyz.copy() for _ in range(4)]
                    for point, sa, sb in [(pp,1,1),(pm,1,-1),(mp,-1,1),(mm,-1,-1)]:
                        point.flat[a] += sa*step
                        point.flat[b] += sb*step
                    expected[a,b] = expected[b,a] = (independent_energy(pp, terms)-independent_energy(pm, terms)
                         -independent_energy(mp, terms)+independent_energy(mm, terms))/(4*step*step)
            hessian_error = float(np.max(np.abs(current.hessian-raw.hessian-expected)))
        require(np.array_equal(raw.coords_angstrom,current.coords_angstrom), 'Current Cartesian geometry changed')
        require(energy_error < 1e-10, 'Added native energy failed independent bias validation')
        require(gradient_error < 1e-8, 'Added native gradient failed independent finite differences')
        require(hessian_error is None or hessian_error < 2e-8,
                'Added native Hessian failed independent energy finite differences')
        if trace['status'] == 'disabled':
            require(raw_bytes == current_bytes, 'Disabled native callback changed intermediate bytes')
        # FREQ uses "ENERGY = value"; MIN uses a whitespace-separated ENERGY
        # table row. Anchor the label so unrelated energy summaries cannot match.
        printed = [float(value.replace('D','E').replace('d','e')) for value in re.findall(
            r'^[ \t]*ENERGY(?:[ \t]*=[ \t]*|[ \t]+)('+NUMBER+r')(?=[ \t\r\n(]|$)',
            text, re.M | re.I)]
        require(printed and min(abs(value-current.energy) for value in printed) < 1e-9,
                'Modified native energy was not found in the GRRM log')
        checked.append({'calc': raw.calc, 'bias_energy_hartree': expected_energy,
                        'added_energy_error_hartree': energy_error,
                        'added_gradient_fd_error_hartree_per_bohr': gradient_error,
                        'added_hessian_energy_fd_error_hartree_per_bohr2': hessian_error,
                        'unrelated_properties_unchanged': True, 'native_GRRM_read_modified_energy': True,
                        'disabled_callback_byte_identical': trace['status'] == 'disabled'})
    if not checked:
        raise ValueError('No bias callback was recorded')
    return {'directory': str(folder), 'basename': base, 'normal_termination': True,
            'checked_native_payloads': checked, 'passed': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    results = [validate(path) for path in args.directories]
    output = {'status': 'passed', 'scope': 'actual native GRRM reads and independent finite differences of the added bias', 'results': results}
    Path(args.output).write_text(json.dumps(output, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
