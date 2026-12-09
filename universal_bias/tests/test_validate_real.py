#!/usr/bin/python3
"""Local validator checks using captured records, without quantum jobs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from universal_bias.add_potential import process_file
from universal_bias.native_io import NativeRecord
from universal_bias.validate_real import validate

FIXTURES = Path(__file__).resolve().parent/'fixtures'
SOURCE = ('# FREQ/HF/STO-3G\n\n0 1\nO 0 0 -0.7\nO 0 0 0.7\n'
          'H 0.96 0 -0.95\nH 0 0.96 0.95\nOptions\nGauProc=1\n'
          'AddTorsionBias\nDihedral 3 1 2 4 K=20 Target=60 Mode=Cosine\nEND\n')


class LiveValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.intermediate = self.folder/'job_LinkJOB.rrm'

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, backend='gaussian', calc='FREQUENCY', disabled=False,
                raw_name='frequency_hf_sto3g_hooh.rrm'):
        raw = (FIXTURES/('native_'+backend)/raw_name).read_bytes()
        raw = raw.replace(b'CALC   = FREQUENCY', ('CALC   = '+calc).encode('ascii'))
        self.intermediate.write_bytes(raw)
        source = SOURCE.replace('AddTorsionBias\n', 'AddTorsionBias\nEnabled=false\n') if disabled else SOURCE
        (self.folder/'job.user.com').write_text(source, encoding='utf-8')
        (self.folder/'job.prepare.json').write_text(json.dumps({'basename': 'job'}), encoding='utf-8')
        process_file(str(self.intermediate), str(self.folder/'job'), 'opaque-id')
        record = NativeRecord(self.intermediate.read_bytes().decode('utf-8'))
        (self.folder/'job.log').write_text('ENERGY = %.16E\nNormal termination of the GRRM Program\n' % record.energy,
                                         encoding='utf-8')
        (self.folder/'job_message_END.rrm').write_bytes(b'')
        self.state_path = next((self.folder/'job.bias_state').glob('*.json'))
        self.trace_path = self.state_path.with_suffix('.trace.jsonl')

    def rehash_tampered_current(self, replacement):
        """Make hashes consistent so a property test exercises strict masking."""
        payload = replacement(self.intermediate.read_bytes())
        self.intermediate.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        state = json.loads(self.state_path.read_text(encoding='utf-8'))
        state['biased_sha256'] = digest
        self.state_path.write_text(json.dumps(state), encoding='utf-8')
        rows = [json.loads(line) for line in self.trace_path.read_text(encoding='utf-8').splitlines()]
        rows[-1]['biased_sha256'] = digest
        self.trace_path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')

    def test_gaussian_and_orca_frequency_records_pass(self):
        self.prepare()
        metrics = validate(self.folder)['checked_native_payloads'][0]
        self.assertLess(metrics['added_energy_error_hartree'], 1e-10)
        self.assertLess(metrics['added_gradient_fd_error_hartree_per_bohr'], 1e-8)
        self.assertLess(metrics['added_hessian_energy_fd_error_hartree_per_bohr2'], 2e-8)
        # Reuse the temporary folder only after removing its prior callback state.
        with tempfile.TemporaryDirectory() as second:
            old_folder, old_intermediate = self.folder, self.intermediate
            self.folder = Path(second)
            self.intermediate = self.folder/'job_LinkJOB.rrm'
            try:
                self.prepare(backend='orca')
                self.assertTrue(validate(self.folder)['passed'])
            finally:
                self.folder, self.intermediate = old_folder, old_intermediate

    def test_force_and_energy_records_pass(self):
        for calc in ('FORCE', 'ENERGY'):
            with tempfile.TemporaryDirectory() as name:
                self.folder = Path(name)
                self.intermediate = self.folder/'job_LinkJOB.rrm'
                self.prepare(calc=calc)
                metrics = validate(self.folder)['checked_native_payloads'][0]
                self.assertEqual(metrics['calc'], calc)
                self.assertIsNone(metrics['added_hessian_energy_fd_error_hartree_per_bohr2'])

    def test_disabled_record_passes_byte_identity(self):
        self.prepare(disabled=True)
        metrics = validate(self.folder)['checked_native_payloads'][0]
        self.assertTrue(metrics['disabled_callback_byte_identical'])
        self.assertEqual(metrics['bias_energy_hartree'], 0.)

    def test_minimum_energy_table_accepts_last_callback_energy(self):
        self.prepare(calc='FORCE', raw_name='force_hf_sto3g_hooh_next.rrm')
        current = NativeRecord(self.intermediate.read_bytes().decode('utf-8'))
        log = ('           ENERGY      \t-148.761989854936\t'
               '                          (   0.000000000000 :    0.000000000000)\n'
               '           Energy      \t%.12f\t'
               '                          (   0.000000000000 :    0.000000000000)\n'
               'Normal termination of the GRRM Program\n') % current.energy
        (self.folder/'job.log').write_text(log, encoding='utf-8')
        self.assertTrue(validate(self.folder)['passed'])

    def test_unrelated_metadata_cannot_hide_behind_updated_hashes(self):
        self.prepare()
        self.rehash_tampered_current(lambda raw: raw.replace(b'METHOD = HF/STO-3G', b'METHOD = HF/3-21G'))
        with self.assertRaisesRegex(ValueError, 'Unrelated native field'):
            validate(self.folder)

    def test_other_energy_fields_are_not_masked(self):
        self.prepare()
        self.rehash_tampered_current(lambda raw: raw.replace(b'    0.000000000000    0.000000000000\n       =',
                                                           b'    0.000000000001    0.000000000000\n       =', 1))
        with self.assertRaisesRegex(ValueError, 'Unrelated native field'):
            validate(self.folder)

    def test_unrequested_force_hessian_is_not_masked(self):
        self.prepare(calc='FORCE')
        self.rehash_tampered_current(lambda raw: raw.replace(b'  0.698205790', b'  0.698205791', 1))
        with self.assertRaisesRegex(ValueError, 'Unrelated native field'):
            validate(self.folder)

    def test_unrequested_energy_gradient_is_not_masked(self):
        self.prepare(calc='ENERGY')
        self.rehash_tampered_current(lambda raw: raw.replace(b'   0.021251386700', b'   0.021251386701', 1))
        with self.assertRaisesRegex(ValueError, 'Unrelated native field'):
            validate(self.folder)

    def test_stale_trace_hash_rejected(self):
        self.prepare()
        rows = [json.loads(line) for line in self.trace_path.read_text(encoding='utf-8').splitlines()]
        rows[-1]['raw_sha256'] = '0'*64
        self.trace_path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Latest trace does not match raw'):
            validate(self.folder)

    def test_optimized_python_keeps_validation_enabled(self):
        self.prepare()
        self.rehash_tampered_current(lambda raw: raw.replace(b'FUZZYV =    1.000000000000',
                                                           b'FUZZYV =    2.000000000000'))
        report = self.folder/'report.json'
        result = subprocess.run([sys.executable, '-O', str(ROOT/'universal_bias/validate_real.py'),
                                 str(self.folder), '--output', str(report)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Unrelated native field', result.stderr)
        self.assertFalse(report.exists())


if __name__ == '__main__':
    unittest.main()
