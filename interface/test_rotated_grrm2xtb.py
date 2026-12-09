#!/usr/bin/python3
"""Independent 36-atom coordinate and derivative covariance checks."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import grrm_xtb_bias as base
import rotated_grrm2xtb as adapter
from test_grrm_xtb_bias import fixture_output


class RotationTests(unittest.TestCase):
    def test_proper_rotation_and_hessian_spectrum(self):
        rotation = adapter.ROTATION
        np.testing.assert_allclose(np.dot(rotation.T, rotation), np.eye(3), atol=3.e-16)
        self.assertAlmostEqual(np.linalg.det(rotation), 1., places=14)
        rng = np.random.RandomState(271828)
        xyz = rng.normal(size=(36, 3))
        rotated = np.dot(xyz, rotation.T)
        np.testing.assert_allclose(np.dot(rotated, rotation), xyz, atol=1.e-15)
        transform = np.kron(np.eye(36), rotation)
        hessian = rng.normal(size=(108, 108))
        hessian = (hessian+hessian.T)/200.
        hessian_rotated = np.dot(transform, np.dot(hessian, transform.T))
        np.testing.assert_allclose(np.linalg.eigvalsh(hessian_rotated),
                                   np.linalg.eigvalsh(hessian), atol=5.e-16)
        np.testing.assert_allclose(np.dot(transform.T, np.dot(hessian_rotated, transform)),
                                   hessian, atol=2.e-16)

    def test_mock_backend_covariance_and_restore(self):
        rng = np.random.RandomState(314159)
        xyz = rng.normal(size=(36, 3))
        gradient = rng.normal(size=(36, 3)) / 10.
        hessian = rng.normal(size=(108, 108))
        hessian = (hessian+hessian.T)/200.
        symbols = ["C"] * 36
        request = ("TASK: ENERGY, GRADIENT, and HESSIAN\nGUESS: MAKE FROM THE BEGINNING\n"
                   "STATE: 1\nNACTIVEATOM / NATOM: 36 / 36\n")
        request += "".join("%s %.12f %.12f %.12f\n" % (a, r[0], r[1], r[2]) for a,r in zip(symbols,xyz))
        request += "NFROZENATOM: 0\n"
        xyz = base.parse_request(request)["coords_angstrom"]
        transform = np.kron(np.eye(36), adapter.ROTATION)
        rotated_gradient = np.dot(gradient, adapter.ROTATION.T)
        rotated_hessian = np.dot(transform, np.dot(hessian, transform.T))
        with tempfile.TemporaryDirectory() as folder:
            basename = os.path.join(folder, "covariance")
            base.atomic_write(basename + "_INP4GEN.rrm", request)

            def backend(command):
                self.assertEqual(command, ["mock-original", basename])
                rotated_req = base.parse_request(base._read(basename+"_INP4GEN.rrm"))
                np.testing.assert_allclose(rotated_req["coords_angstrom"],
                                           np.dot(xyz, adapter.ROTATION.T), atol=1.e-15)
                raw, _, _ = fixture_output(36)
                parsed = base.RrmResult(raw,36)
                output = parsed.biased_text(0., rotated_gradient-parsed.gradient,
                                           rotated_hessian-parsed.hessian)
                lines = output.splitlines(True)
                lines[2:38] = ["%s %.14f %.14f %.14f\n" % (a,r[0],r[1],r[2]) for a,r in zip(symbols,rotated_req["coords_angstrom"])]
                base.atomic_write(basename+"_OUT4GEN.rrm", "".join(lines))
                return 0

            with mock.patch.object(adapter.subprocess,"call",side_effect=backend):
                self.assertEqual(adapter.run(basename,backend="mock-original"),0)
            self.assertEqual(base._read(basename+"_INP4GEN.rrm"),request)
            result = base.RrmResult(base._read(basename+"_OUT4GEN.rrm"),36)
            np.testing.assert_allclose(result.coords_angstrom,xyz,atol=5.e-13)
            np.testing.assert_allclose(result.gradient,gradient,atol=3.e-15)
            np.testing.assert_allclose(result.hessian,hessian,rtol=1.e-8,atol=7.e-12)
            np.testing.assert_allclose(np.linalg.eigvalsh(result.hessian),
                                       np.linalg.eigvalsh(hessian),atol=1.e-10)
            self.assertEqual(result.energy,-42.125)
            self.assertTrue(os.path.exists(basename+"_OUT4GEN.rotated.rrm"))
            with mock.patch.object(adapter.subprocess,"call",return_value=19):
                self.assertEqual(adapter.run(basename,backend="mock-original"),19)
            self.assertEqual(base._read(basename+"_INP4GEN.rrm"),request)

    def test_input_restored_after_exception(self):
        from test_grrm_xtb_bias import request_text
        with tempfile.TemporaryDirectory() as folder:
            basename = os.path.join(folder,"failing")
            raw = request_text()
            base.atomic_write(basename+"_INP4GEN.rrm",raw)
            with mock.patch.object(adapter.subprocess,"call",side_effect=OSError("mock failure")):
                with self.assertRaises(OSError):
                    adapter.run(basename,backend="mock-original")
            self.assertEqual(base._read(basename+"_INP4GEN.rrm"),raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
