#!/usr/bin/python3
"""Native hook interchange/transaction checks, including independent bias FD.

The general-interface fixture is synthetic and explicitly labelled. Three
native Gaussian files are unmodified native-interface captures.
"""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from universal_bias.native_io import NativeRecord
from universal_bias.add_potential import process_file
from universal_bias import add_potential as hook

FIXTURES = Path(__file__).resolve().parent/'fixtures'
RAW = (FIXTURES/'general_interface_reference.rrm').read_text()
REFERENCE = json.loads((FIXTURES/'general_interface_reference.json').read_text())
SOURCE = ('# FREQ/HF/STO-3G\n\n0 1\nO 0 0 -0.7\nO 0 0 0.7\n'
          'H 0.96 0 -0.95\nH 0 0.96 0.95\nOptions\nGauProc=1\n'
          'AddTorsionBias\nDihedral 3 1 2 4 K=20 Target=60 Mode=Cosine\nEND\n')
BOHR_TO_ANGSTROM = .529177210903
HARTREE_TO_KJ_MOL = 2625.4996394799


def independent_bias(coords_bohr,target_deg=60.):
    i,j,k,l = np.asarray(coords_bohr)[[2,0,1,3]]
    axis = k-j
    axis /= np.linalg.norm(axis)
    v,w = i-j,l-k
    v -= np.dot(v,axis)*axis
    w -= np.dot(w,axis)*axis
    phi = math.atan2(np.dot(axis,np.cross(v,w)),np.dot(v,w))
    return 20./HARTREE_TO_KJ_MOL*(1.-math.cos(phi-math.radians(target_deg)))


def independent_gradient(coords_bohr,target_deg=60.,step=1.e-5):
    out = np.zeros((4,3))
    for atom in range(4):
        for component in range(3):
            plus,minus = coords_bohr.copy(),coords_bohr.copy()
            plus[atom,component] += step
            minus[atom,component] -= step
            out[atom,component] = (independent_bias(plus,target_deg)-independent_bias(minus,target_deg))/(2.*step)
    return out


class RecordTests(unittest.TestCase):
    def test_reference_parser_and_lower_triangle_order(self):
        record = NativeRecord(RAW)
        self.assertEqual(record.symbols,REFERENCE['symbols'])
        self.assertEqual(record.energy,REFERENCE['energy_hartree'])
        np.testing.assert_array_equal(record.coords_angstrom,REFERENCE['coords_angstrom'])
        np.testing.assert_allclose(record.gradient,np.asarray(REFERENCE['gradient_hartree_bohr']).reshape(4,3),atol=1.e-14)
        np.testing.assert_allclose(record.hessian,REFERENCE['hessian_hartree_bohr2'],atol=1.e-14)

    def test_derivative_addition_preserves_other_sections(self):
        record = NativeRecord(RAW)
        gradient = np.arange(12).reshape(4,3)*.001
        hessian = np.eye(12)*.25
        modified = record.biased_text(.25,gradient,hessian)
        parsed = NativeRecord(modified)
        self.assertAlmostEqual(parsed.energy,record.energy+.25,places=12)
        np.testing.assert_allclose(parsed.gradient,record.gradient+gradient,atol=5.e-10)
        np.testing.assert_allclose(parsed.hessian,record.hessian+hessian,atol=5.e-10)
        self.assertEqual(RAW[:RAW.index('ENERGY')],modified[:modified.index('ENERGY')])
        self.assertEqual(RAW[RAW.index('DIPOLE DERIVATIVES'):],modified[modified.index('DIPOLE DERIVATIVES'):])
        self.assertIn('S**2 = 0.123456789012\n',modified)
        self.assertIn('DIPOLE = 0.123456789012 0.234567890123 0.345678901234\n',modified)
        self.assertIn('0.125000000000 0.250000000000\n= 0.500000000000',modified)

    def test_energy_only_change_does_not_touch_derivative_payload(self):
        modified = NativeRecord(RAW).biased_text(.25)
        self.assertEqual(RAW[RAW.index('GRADIENT'):],modified[modified.index('GRADIENT'):])

    def test_nonfinite_and_truncated_hessian_rejected(self):
        for malformed in (RAW.replace('-150.000000000000','NaN'),
                          RAW[:RAW.index('DIPOLE DERIVATIVES')-30]):
            with self.assertRaises(ValueError):
                NativeRecord(malformed)


class NativeGaussianRecordTests(unittest.TestCase):
    def test_capture_provenance_and_native_frequency_values(self):
        folder = FIXTURES/'native_gaussian'
        provenance = json.loads((folder/'provenance.json').read_text())
        for name,metadata in provenance['files'].items():
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),metadata['sha256'])
            record = NativeRecord((folder/name).read_text())
            self.assertAlmostEqual(record.energy,metadata['energy_hartree'],places=12)
            self.assertEqual(record.symbols,['O','O','H','H'])
        record = NativeRecord((folder/'frequency_hf_sto3g_hooh.rrm').read_text())
        self.assertEqual(record.calc,'FREQUENCY')
        np.testing.assert_allclose(record.coords_angstrom,REFERENCE['coords_angstrom'],atol=1.e-12)
        self.assertAlmostEqual(record.gradient[0,0],.021251386700,places=12)
        self.assertAlmostEqual(record.hessian[0,0],.698205790,places=9)
        self.assertAlmostEqual(record.hessian[5,2],-.594469854,places=9)
        self.assertAlmostEqual(record.hessian[5,5],.716453770,places=9)
        self.assertAlmostEqual(record.hessian[11,10],.133201862,places=9)

    def test_real_native_prefix_and_property_payload_are_preserved(self):
        raw = (FIXTURES/'native_gaussian'/'frequency_hf_sto3g_hooh.rrm').read_text()
        record = NativeRecord(raw)
        modified = record.biased_text(.1,np.ones((4,3))*.001,np.eye(12)*.01)
        self.assertEqual(raw[:raw.index('RESULTS')],modified[:modified.index('RESULTS')])
        self.assertEqual(raw[raw.index('DIPOLE DERIVATIVES'):],modified[modified.index('DIPOLE DERIVATIVES'):])
        self.assertIn('DIPOLE =    0.548401835000    0.548401835000   -0.000000000000',modified)


class NativeOrcaRecordTests(unittest.TestCase):
    def test_real_orca_frequency_capture_and_roundtrip(self):
        folder = FIXTURES/'native_orca'
        provenance = json.loads((folder/'provenance.json').read_text())
        path = folder/provenance['file']
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),provenance['sha256'])
        raw = path.read_text()
        record = NativeRecord(raw)
        self.assertEqual(record.calc,'FREQUENCY')
        self.assertAlmostEqual(record.energy,provenance['energy_hartree'],places=12)
        self.assertEqual(record.symbols,['O','O','H','H'])
        np.testing.assert_allclose(record.coords_angstrom,REFERENCE['coords_angstrom'],atol=1.e-12)
        self.assertAlmostEqual(record.hessian[0,0],.698205627,places=9)
        modified = record.biased_text(.1,np.ones((4,3))*.001,np.eye(12)*.01)
        parsed = NativeRecord(modified)
        self.assertAlmostEqual(parsed.energy,record.energy+.1,places=12)
        np.testing.assert_allclose(parsed.gradient,record.gradient+.001,atol=5.e-10)
        np.testing.assert_allclose(parsed.hessian,record.hessian+np.eye(12)*.01,atol=5.e-10)
        self.assertEqual(raw[:raw.index('RESULTS')],modified[:modified.index('RESULTS')])
        self.assertEqual(raw[raw.index('DIPOLE DERIVATIVES'):],modified[modified.index('DIPOLE DERIVATIVES'):])


class TransactionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.directory = Path(self.folder.name)
        self.path = self.directory/'job_native.rrm'
        self.path.write_text(RAW)
        self.source = self.directory/'job.user.com'
        self.source.write_text(SOURCE)
        self.jobbase = str(self.directory/'job')

    def tearDown(self):
        self.folder.cleanup()

    def apply(self,path=None,process='0'):
        return process_file(str(path or self.path),self.jobbase,process,source_path=str(self.source))

    def check_bias(self,target_deg=60.):
        original = NativeRecord(RAW)
        modified = NativeRecord(self.path.read_text())
        coords_bohr = original.coords_angstrom/BOHR_TO_ANGSTROM
        self.assertAlmostEqual(modified.energy-original.energy,independent_bias(coords_bohr,target_deg),places=10)
        expected_g = independent_gradient(coords_bohr,target_deg)
        np.testing.assert_allclose(modified.gradient-original.gradient,expected_g,rtol=1.e-6,atol=5.e-10)
        # Independent finite differences of the scalar potential, not the module
        # gradient, check all diagonal and mixed Cartesian Hessian entries.
        step = 2.e-4
        expected_h = np.empty((12,12))
        for a in range(12):
            for b in range(a+1):
                pp,pm,mp,mm = [coords_bohr.copy() for _ in range(4)]
                for coords,sa,sb in ((pp,1,1),(pm,1,-1),(mp,-1,1),(mm,-1,-1)):
                    coords.flat[a] += sa*step
                    coords.flat[b] += sb*step
                value = (independent_bias(pp,target_deg)-independent_bias(pm,target_deg)
                         -independent_bias(mp,target_deg)+independent_bias(mm,target_deg))/(4*step*step)
                expected_h[a,b] = expected_h[b,a] = value
        np.testing.assert_allclose(modified.hessian-original.hessian,expected_h,rtol=3.e-5,atol=1.e-8)

    def test_applies_once_and_repeated_read_is_identical(self):
        self.assertEqual(self.apply()['status'],'applied')
        first = self.path.read_bytes()
        self.check_bias()
        self.assertEqual(self.apply()['status'],'duplicate')
        self.assertEqual(self.path.read_bytes(),first)

    def test_regenerated_raw_at_same_geometry_is_processed_once(self):
        self.apply()
        first = self.path.read_bytes()
        self.path.write_text(RAW)
        self.assertEqual(self.apply()['status'],'applied')
        self.assertEqual(self.path.read_bytes(),first)
        self.assertEqual(self.apply()['status'],'duplicate')

    def test_process_files_are_independent(self):
        second = self.directory/'job_P1_native.rrm'
        second.write_text(RAW)
        self.assertEqual(self.apply(process='0')['status'],'applied')
        self.assertEqual(self.apply(path=second,process='1')['status'],'applied')
        self.assertEqual(self.path.read_bytes(),second.read_bytes())
        self.assertEqual(self.apply(process='0')['status'],'duplicate')
        self.assertEqual(self.apply(path=second,process='1')['status'],'duplicate')

    def test_native_process_argument_is_opaque_not_integer(self):
        self.assertEqual(self.apply(process='job_P1')['status'],'applied')
        first = self.path.read_bytes()
        self.assertEqual(self.apply(process='job_P1')['status'],'duplicate')
        self.assertEqual(self.path.read_bytes(),first)

    def test_disabled_bias_preserves_native_bytes(self):
        self.source.write_text(SOURCE.replace('AddTorsionBias\n','AddTorsionBias\nEnabled=false\n'))
        self.assertEqual(self.apply()['status'],'disabled')
        self.assertEqual(self.path.read_text(),RAW)

    def test_config_change_does_not_add_on_top_of_old_bias(self):
        self.apply()
        self.source.write_text(SOURCE.replace('Target=60','Target=0'))
        try:
            result = self.apply()
        except ValueError:
            # A closed failure requiring a fresh job is also acceptable;
            # silently adding a second bias onto the old biased file is not.
            return
        self.assertEqual(result['status'],'applied')
        self.check_bias(target_deg=0.)

    def test_native_force_preserves_placeholder_hessian_exactly(self):
        raw = (FIXTURES/'native_gaussian'/'force_hf_sto3g_hooh_initial.rrm').read_text()
        self.path.write_text(raw)
        original = NativeRecord(raw)
        self.assertEqual(original.calc,'FORCE')
        self.assertEqual(self.apply()['status'],'applied')
        modified = self.path.read_text()
        self.assertEqual(raw[raw.index('HESSIAN'):],modified[modified.index('HESSIAN'):])
        self.assertEqual(raw[:raw.index('RESULTS')],modified[:modified.index('RESULTS')])
        parsed = NativeRecord(modified)
        self.assertGreater(np.max(np.abs(parsed.gradient-original.gradient)),1.e-5)

    def test_native_frequency_adds_hessian_and_restart_is_idempotent(self):
        raw = (FIXTURES/'native_gaussian'/'frequency_hf_sto3g_hooh.rrm').read_text()
        self.path.write_text(raw)
        original = NativeRecord(raw)
        self.assertEqual(self.apply()['status'],'applied')
        modified = self.path.read_text()
        parsed = NativeRecord(modified)
        self.assertGreater(np.max(np.abs(parsed.hessian-original.hessian)),1.e-5)
        self.assertEqual(self.apply()['status'],'duplicate')
        self.assertEqual(self.path.read_text(),modified)

    def test_missing_native_calc_header_is_rejected(self):
        self.path.write_text(RAW.replace('CALC = FREQUENCY\n',''))
        with self.assertRaises(ValueError):
            self.apply()

    def test_energy_calc_changes_only_energy_even_with_derivative_payload(self):
        # Deliberately keep the known FORCE derivative payload: CALC must be
        # authoritative instead of guessing task type from zero/nonzero values.
        raw = (FIXTURES/'native_gaussian'/'force_hf_sto3g_hooh_initial.rrm').read_text()
        raw = raw.replace('CALC   = FORCE','CALC   = ENERGY')
        self.path.write_text(raw)
        self.assertEqual(self.apply()['status'],'applied')
        modified = self.path.read_text()
        self.assertEqual(raw[raw.index('GRADIENT'):],modified[modified.index('GRADIENT'):])
        self.assertNotEqual(NativeRecord(raw).energy,NativeRecord(modified).energy)

    def test_cli_failure_preserves_raw_and_quarantines_intermediate(self):
        malformed = RAW.replace('CALC = FREQUENCY\n','')
        self.path.write_text(malformed)
        result = subprocess.run([sys.executable,str(ROOT/'universal_bias/add_potential.py'),
                                 str(self.path),self.jobbase,'opaque_worker'],
                                stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b'Unsupported/missing native CALC',result.stderr)
        self.assertTrue(self.path.read_bytes().startswith(b'ERROR: external bias callback failed:'))
        with self.assertRaises(ValueError):
            NativeRecord(self.path.read_text())
        backups = list(self.directory.glob('job_native.rrm.bias_failure.*.rrm'))
        self.assertEqual(len(backups),1)
        self.assertEqual(backups[0].read_text(),malformed)
        self.assertEqual(self.source.read_text(),SOURCE)

    def test_recovery_after_prepared_state_before_payload_commit(self):
        original_atomic = hook.atomic_bytes
        def interrupt(path,data):
            if Path(path).resolve() == self.path.resolve():
                raise OSError('simulated interruption before payload replacement')
            return original_atomic(path,data)
        with mock.patch.object(hook,'atomic_bytes',side_effect=interrupt):
            with self.assertRaises(OSError):
                self.apply()
        self.assertEqual(self.path.read_text(),RAW)
        self.assertEqual(self.apply()['status'],'applied')
        self.check_bias()
        first = self.path.read_bytes()
        self.assertEqual(self.apply()['status'],'duplicate')
        self.assertEqual(self.path.read_bytes(),first)

    def test_recovery_after_payload_commit_before_trace(self):
        original_atomic = hook.atomic_bytes
        def interrupt(path,data):
            result = original_atomic(path,data)
            if Path(path).resolve() == self.path.resolve():
                raise OSError('simulated interruption after payload replacement')
            return result
        with mock.patch.object(hook,'atomic_bytes',side_effect=interrupt):
            with self.assertRaises(OSError):
                self.apply()
        first = self.path.read_bytes()
        self.check_bias()
        self.assertEqual(self.apply()['status'],'duplicate')
        self.assertEqual(self.path.read_bytes(),first)

    def test_two_callback_processes_apply_same_file_only_once(self):
        command = [sys.executable,str(ROOT/'universal_bias/add_potential.py'),str(self.path),self.jobbase]
        children = [subprocess.Popen(command+[worker],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                    for worker in ('worker_A','worker_B')]
        for child in children:
            stdout,stderr = child.communicate(timeout=30.)
            self.assertEqual(child.returncode,0,stderr.decode('utf-8',errors='replace'))
        self.check_bias()
        first = self.path.read_bytes()
        self.assertEqual(self.apply(process='worker_C')['status'],'duplicate')
        self.assertEqual(self.path.read_bytes(),first)

    def test_orca_force_mask_respects_calc_even_if_hessian_is_nonzero(self):
        # Native records can retain a previous FC payload; task selection must
        # come from CALC, never from Hessian values or the LINK backend name.
        raw = (FIXTURES/'native_orca'/'frequency_hf_sto3g_hooh.rrm').read_text()
        raw = raw.replace('CALC   = FREQUENCY','CALC   = FORCE')
        self.path.write_text(raw)
        self.source.write_text(SOURCE.replace('# FREQ/HF/STO-3G','%link=orca\n# FREQ').replace('GauProc=1','OrcaProc=1'))
        self.assertEqual(self.apply(process='job_P1')['status'],'applied')
        modified = self.path.read_text()
        self.assertEqual(raw[raw.index('HESSIAN'):],modified[modified.index('HESSIAN'):])
        self.assertEqual(raw[:raw.index('RESULTS')],modified[:modified.index('RESULTS')])

    def test_orca_and_gaussian_receive_same_added_terms_at_same_geometry(self):
        frequency = 'frequency_hf_sto3g_hooh.rrm'
        additions = []
        for backend in ('native_gaussian','native_orca'):
            path = self.directory/(backend+'.rrm')
            raw = (FIXTURES/backend/frequency).read_text()
            path.write_text(raw)
            self.assertEqual(self.apply(path=path,process=backend)['status'],'applied')
            original,modified = NativeRecord(raw),NativeRecord(path.read_text())
            additions.append((modified.energy-original.energy,
                              modified.gradient-original.gradient,
                              modified.hessian-original.hessian))
        self.assertAlmostEqual(additions[0][0],additions[1][0],places=12)
        np.testing.assert_allclose(additions[0][1],additions[1][1],atol=5.e-10)
        np.testing.assert_allclose(additions[0][2],additions[1][2],atol=5.e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
