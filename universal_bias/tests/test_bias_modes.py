#!/usr/bin/python3
"""Replay native captures through the inline torsion callback, without QC jobs.

Gaussian and ORCA inputs are captured real FREQUENCY payloads. The public
general-interface payload is explicitly synthetic, not an actual xTB run.
Expected derivatives come from a separate scalar potential and Cartesian
energy differences; the production torsion or derivative evaluator is unused.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from universal_bias.add_potential import process_file
from universal_bias.native_io import NativeRecord
from universal_bias.validate_real import validate

FIXTURES = Path(__file__).resolve().parent / 'fixtures'
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_KJ_MOL = 2625.4996394799
CAPTURES = (
    ('gaussian_capture', FIXTURES / 'native_gaussian' / 'frequency_hf_sto3g_hooh.rrm'),
    ('orca_capture', FIXTURES / 'native_orca' / 'frequency_hf_sto3g_hooh.rrm'),
    ('synthetic_general_interface', FIXTURES / 'general_interface_reference.rrm'),
)


def term(mode, strength, target, width=None, indices=(3, 1, 2, 4)):
    result = {'mode': mode.lower(), 'k_kj_mol': strength,
              'target_deg': target, 'indices_1based': list(indices)}
    if width is not None:
        result['width_deg'] = width
    return result


MODES = (
    term('harmonic', 20., 60.),
    term('pseudohuber', 31., -35., 22.),
    # A broad hill makes neighboring images significant: a wrapped single
    # Gaussian would fail the energy and derivative checks below.
    term('gaussian', 24., -60., 125.),
    term('polynomial', 18., 65., 55.),
)


def independent_energy(coords_bohr, terms):
    """Scalar definitions plus projected-vector torsion, independently evaluated."""
    total = 0.
    for entry in terms:
        a, b, c, d = coords_bohr[np.asarray(entry['indices_1based']) - 1]
        axis = c - b
        axis = axis / np.linalg.norm(axis)
        left, right = a - b, d - c
        left = left - np.dot(left, axis) * axis
        right = right - np.dot(right, axis) * axis
        angle = math.atan2(np.dot(axis, np.cross(left, right)), np.dot(left, right))
        delta = math.atan2(math.sin(angle - math.radians(entry['target_deg'])),
                           math.cos(angle - math.radians(entry['target_deg'])))
        mode = entry['mode']
        strength = entry['k_kj_mol'] / HARTREE_TO_KJ_MOL
        if mode == 'harmonic':
            value = 0.5 * delta ** 2
        elif mode == 'pseudohuber':
            width = math.radians(entry['width_deg'])
            value = math.sqrt(delta ** 2 + width ** 2) - width
        elif mode == 'gaussian':
            width = math.radians(entry['width_deg'])
            # Fixed direct image sum is ample for the tested widths <=125deg;
            # it deliberately does not reproduce production tail selection.
            value = sum(math.exp(-(delta + 2. * math.pi * image) ** 2 /
                                 (2. * width ** 2)) for image in range(-12, 13))
        elif mode == 'polynomial':
            width = math.radians(entry['width_deg'])
            value = max(0., 1. - (delta / width) ** 2) ** 3
        else:
            raise AssertionError('Unknown reference mode: ' + mode)
        total += strength * value
    return total


def independent_derivatives(coords_bohr, terms, hessian=True):
    """Cartesian finite differences of the independent scalar only."""
    gradient = np.zeros_like(coords_bohr)
    step = 1.e-5
    for component in range(coords_bohr.size):
        plus, minus = coords_bohr.copy(), coords_bohr.copy()
        plus.flat[component] += step
        minus.flat[component] -= step
        gradient.flat[component] = (independent_energy(plus, terms) -
                                    independent_energy(minus, terms)) / (2. * step)
    if not hessian:
        return gradient, None
    result = np.zeros((coords_bohr.size, coords_bohr.size))
    step = 2.e-4
    for first in range(coords_bohr.size):
        for second in range(first + 1):
            values = []
            for sign_first, sign_second in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                point = coords_bohr.copy()
                point.flat[first] += sign_first * step
                point.flat[second] += sign_second * step
                values.append(independent_energy(point, terms))
            result[first, second] = result[second, first] = (
                values[0] - values[1] - values[2] + values[3]) / (4. * step ** 2)
    return gradient, result


def source_input(terms, enabled=True):
    header = ('# FREQ/HF/STO-3G\n\n0 1\nO 0 0 -0.7\nO 0 0 0.7\n'
              'H 0.96 0 -0.95\nH 0 0.96 0.95\nOptions\nGauProc=1\n'
              'AddTorsionBias\n')
    rows = [] if enabled else ['Enabled=false']
    for entry in terms:
        # Mixed case exercises inline normalization before callback dispatch.
        mode = {'harmonic': 'hArMoNiC', 'pseudohuber': 'PsEuDoHuBeR',
                'gaussian': 'GaUsSiAn', 'polynomial': 'PoLyNoMiAl'}[entry['mode']]
        row = 'Dihedral {} K={} Target={} Mode={}'.format(
            ' '.join(str(i) for i in entry['indices_1based']),
            entry['k_kj_mol'], entry['target_deg'], mode)
        if 'width_deg' in entry:
            row += ' Width={}'.format(entry['width_deg'])
        rows.append(row)
    return header + '\n'.join(rows) + '\nEND\n'


class NativeBiasModeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.serial = 0

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, fixture, terms, calc='FREQUENCY', enabled=True):
        self.serial += 1
        folder = self.folder / ('replay_%02d' % self.serial)
        folder.mkdir()
        path = folder / 'job_LinkJOB.rrm'
        source = folder / 'job.user.com'
        raw = fixture.read_bytes()
        raw = re.sub(br'(?m)^(CALC[ \t]*=[ \t]*)FREQUENCY',
                     lambda match: match.group(1) + calc.encode('ascii'), raw)
        path.write_bytes(raw)
        source.write_text(source_input(terms, enabled), encoding='utf-8')
        result = process_file(str(path), str(folder / 'job'), 'opaque-worker-id')
        return {'folder': folder, 'path': path, 'source': source,
                'raw': raw, 'result': result}

    def assert_payload(self, replay, terms):
        before = NativeRecord(replay['raw'].decode('utf-8'))
        after = NativeRecord(replay['path'].read_bytes().decode('utf-8'))
        xyz = before.coords_angstrom / BOHR_TO_ANGSTROM
        expected_energy = independent_energy(xyz, terms)
        self.assertAlmostEqual(after.energy - before.energy, expected_energy, delta=1.e-10)
        np.testing.assert_array_equal(after.coords_angstrom, before.coords_angstrom)
        self.assertEqual(after.symbols, before.symbols)
        expected_gradient, expected_hessian = independent_derivatives(
            xyz, terms, hessian=before.calc == 'FREQUENCY')
        if before.calc in ('FORCE', 'FREQUENCY'):
            np.testing.assert_allclose(after.gradient - before.gradient, expected_gradient,
                                       rtol=3.e-6, atol=6.e-10)
        else:
            np.testing.assert_array_equal(after.gradient, before.gradient)
        if before.calc == 'FREQUENCY':
            np.testing.assert_allclose(after.hessian - before.hessian, expected_hessian,
                                       rtol=5.e-5, atol=2.e-8)
        else:
            np.testing.assert_array_equal(after.hessian, before.hessian)
        before_text, after_text = before.text, after.text
        self.assertEqual(before_text[:before_text.index('ENERGY =')],
                         after_text[:after_text.index('ENERGY =')])
        self.assertEqual(before_text[before_text.index('DIPOLE DERIVATIVES'):],
                         after_text[after_text.index('DIPOLE DERIVATIVES'):])
        return before, after

    def test_all_modes_frequency_real_captures_and_synthetic_general_interface(self):
        for label, fixture in CAPTURES:
            for entry in MODES:
                with self.subTest(fixture=label, mode=entry['mode']):
                    replay = self.prepare(fixture, [entry])
                    self.assertEqual(replay['result']['status'], 'applied')
                    traced = replay['result']['terms'][0]
                    self.assertEqual(traced['mode'], entry['mode'])
                    self.assertEqual(traced.get('width_deg'), entry.get('width_deg'))
                    self.assert_payload(replay, [entry])

    def test_all_modes_energy_and_force_leave_unrequested_blocks_byte_identical(self):
        for calc in ('ENERGY', 'FORCE'):
            for entry in MODES:
                with self.subTest(calc=calc, mode=entry['mode']):
                    replay = self.prepare(CAPTURES[0][1], [entry], calc=calc)
                    self.assert_payload(replay, [entry])
                    raw, modified = replay['raw'], replay['path'].read_bytes()
                    section = b'GRADIENT' if calc == 'ENERGY' else b'HESSIAN'
                    self.assertEqual(raw[raw.index(section):], modified[modified.index(section):])

    def test_hills_have_maxima_and_restraints_have_minima_at_target(self):
        for mode in ('harmonic', 'pseudohuber', 'gaussian', 'polynomial'):
            with self.subTest(mode=mode):
                entry = term(mode, 20., 90., None if mode == 'harmonic' else 35.)
                replay = self.prepare(CAPTURES[0][1], [entry])
                before, after = self.assert_payload(replay, [entry])
                curvature = (after.hessian - before.hessian)[9, 9]
                if mode in ('gaussian', 'polynomial'):
                    self.assertLess(curvature, 0.)
                    self.assertGreater(after.energy - before.energy, 0.)
                else:
                    self.assertGreater(curvature, 0.)
                    self.assertAlmostEqual(after.energy - before.energy, 0., delta=1.e-10)

    def test_compact_polynomial_outside_support_is_zero(self):
        entry = term('polynomial', 200., -60., 40.)
        replay = self.prepare(CAPTURES[1][1], [entry])
        before, after = self.assert_payload(replay, [entry])
        self.assertEqual(replay['result']['bias_energy_hartree'], 0.)
        self.assertEqual(after.energy, before.energy)
        np.testing.assert_array_equal(after.gradient, before.gradient)
        np.testing.assert_array_equal(after.hessian, before.hessian)

    def test_multiple_modes_sum_and_repeated_callback_is_idempotent(self):
        replay = self.prepare(CAPTURES[1][1], list(MODES))
        self.assert_payload(replay, list(MODES))
        self.assertEqual(len(replay['result']['terms']), 4)
        first_bytes = replay['path'].read_bytes()
        result = process_file(str(replay['path']), str(replay['folder'] / 'job'), 'different-worker-id')
        self.assertEqual(result['status'], 'duplicate')
        self.assertEqual(replay['path'].read_bytes(), first_bytes)

    def test_disabled_multiple_modes_preserve_native_bytes(self):
        replay = self.prepare(CAPTURES[0][1], list(MODES), enabled=False)
        self.assertEqual(replay['result']['status'], 'disabled')
        self.assertEqual(replay['result']['terms'], [])
        self.assertEqual(replay['path'].read_bytes(), replay['raw'])

    def test_mode_and_width_switch_recomputes_from_original_raw_snapshot(self):
        replay = self.prepare(CAPTURES[0][1], [MODES[0]])
        original_sha = hashlib.sha256(replay['raw']).hexdigest()
        state_folder = replay['folder'] / 'job.bias_state'
        state_path = next(state_folder.glob('*.json'))
        for entry in (MODES[1], MODES[2], MODES[3], term('gaussian', 24., -60., 45.)):
            with self.subTest(mode=entry['mode'], width=entry.get('width_deg')):
                replay['source'].write_text(source_input([entry]), encoding='utf-8')
                result = process_file(str(replay['path']), str(replay['folder'] / 'job'), 'switch')
                self.assertEqual(result['status'], 'applied')
                self.assert_payload(replay, [entry])
                state = json.loads(state_path.read_text(encoding='utf-8'))
                self.assertEqual(state['raw_sha256'], original_sha)
                self.assertEqual((state_folder / state['raw_snapshot']).read_bytes(), replay['raw'])
        self.assertEqual(len(list(state_folder.glob('*.raw.rrm'))), 1)
        replay['source'].write_text(source_input(list(MODES), enabled=False), encoding='utf-8')
        result = process_file(str(replay['path']), str(replay['folder'] / 'job'), 'disable')
        self.assertEqual(result['status'], 'disabled')
        self.assertEqual(replay['path'].read_bytes(), replay['raw'])

    def test_completed_run_validator_accepts_each_mode_replay(self):
        # These local log/END markers are synthetic validation scaffolding,
        # not evidence that the new potential has run in a live GRRM job.
        for entry in MODES:
            with self.subTest(mode=entry['mode']):
                replay = self.prepare(CAPTURES[0][1], [entry])
                folder = replay['folder']
                (folder / 'job.prepare.json').write_text(json.dumps({'basename': 'job'}), encoding='utf-8')
                energy = NativeRecord(replay['path'].read_bytes().decode('utf-8')).energy
                (folder / 'job.log').write_text(
                    'ENERGY = %.16E\nNormal termination of the GRRM Program\n' % energy,
                    encoding='utf-8')
                (folder / 'job_message_END.rrm').write_bytes(b'')
                report = validate(folder)
                self.assertTrue(report['passed'])
                self.assertEqual(len(report['checked_native_payloads']), 1)
                metrics = report['checked_native_payloads'][0]
                self.assertEqual(metrics['calc'], 'FREQUENCY')
                self.assertLess(metrics['added_energy_error_hartree'], 1.e-10)
                self.assertLess(metrics['added_gradient_fd_error_hartree_per_bohr'], 1.e-8)
                self.assertLess(metrics['added_hessian_energy_fd_error_hartree_per_bohr2'], 2.e-8)


if __name__ == '__main__':
    unittest.main()
