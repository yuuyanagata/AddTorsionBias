#!/usr/bin/python3
"""Adapter tests using a mocked grrm2xtb output."""

import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grrm_xtb_bias as adapter


COORDS = np.asarray([[1., 0., 0.], [0., 0., 0.], [0., 0., 1.], [0., 1., 1.]])
SYMBOLS = ["C", "C", "C", "O"]


def request_text(task="ENERGY, GRADIENT, and HESSIAN", nfrozen=0, nactive=4):
    geometry = "".join("%s %.12f %.12f %.12f\n" % (symbol, xyz[0], xyz[1], xyz[2])
                       for symbol, xyz in zip(SYMBOLS, COORDS))
    return ("TASK: " + task + "\nGUESS: MAKE FROM THE BEGINNING\nSTATE: 1\n"
            "NACTIVEATOM / NATOM: %d / 4\n" % nactive + geometry + "NFROZENATOM: %d\n" % nfrozen)


def fixture_output(natom=4):
    dim = 3 * natom
    coords = COORDS if natom == 4 else np.arange(dim).reshape(natom, 3) / 10.
    symbols = SYMBOLS if natom == 4 else ["C"] * natom
    gradient = np.arange(dim, dtype=float).reshape(natom, 3) / 100.
    hessian = np.arange(dim * dim, dtype=float).reshape(dim, dim) / 1000.
    hessian = (hessian + hessian.T) / 2.
    geometry = "".join("%s %.12f %.12f %.12f\n" % (symbol, xyz[0], xyz[1], xyz[2])
                       for symbol, xyz in zip(symbols, coords))
    result = ("RESULTS\nCURRENT COORDINATE\n" + geometry +
              "ENERGY = -42.125000000000 0.000000000000 0.000000000000\n"
              "= 0.000000000000 0.000000000000 0.000000000000\nS**2 = 0.000000000000\nGRADIENT\n")
    result += "".join("%.16E\n" % value for value in gradient.reshape(-1))
    result += "DIPOLE = 0.1234 0.5678 0.9101112\nHESSIAN\n"
    result += "".join(adapter.serialize_hessian(hessian))
    result += "DIPOLE DERIVATIVES\n" + "0.000000000000 0.000000000000 0.000000000000\n" * dim
    result += "POLARIZABILITY\n0.0\n0.0 0.0\n0.0 0.0 0.0\n"
    return result, gradient, hessian


class SerializationTests(unittest.TestCase):
    def test_cpp_block5_roundtrip(self):
        for natom in (4, 5, 36):
            text, gradient, hessian = fixture_output(natom)
            result = adapter.RrmResult(text, natom)
            np.testing.assert_array_equal(result.gradient, gradient)
            np.testing.assert_allclose(result.hessian, hessian, rtol=0., atol=1.e-13)
            self.assertEqual(result.energy, -42.125)
            positions = list(adapter.hessian_positions(3 * natom))
            self.assertEqual(sum(len(row) for row in positions), (3*natom)*(3*natom+1)//2)
            for line, components in zip(adapter.serialize_hessian(hessian), positions):
                self.assertEqual(len(line.rstrip("\n")), 16*len(components))

    def test_preserve_noncalculation_sections(self):
        raw, gradient, hessian = fixture_output()
        result = adapter.RrmResult(raw, 4)
        biased = result.biased_text(.25, np.ones((4, 3))*.0123, np.eye(12)*.5)
        parsed = adapter.RrmResult(biased, 4)
        np.testing.assert_allclose(parsed.gradient, gradient + .0123, atol=1.e-15)
        np.testing.assert_allclose(parsed.hessian, hessian + np.eye(12)*.5, rtol=1.e-9, atol=5.e-10)
        self.assertEqual(parsed.energy, -41.875)
        self.assertEqual(raw[:raw.index("ENERGY")], biased[:biased.index("ENERGY")])
        self.assertEqual(raw[raw.index("DIPOLE DERIVATIVES"):], biased[biased.index("DIPOLE DERIVATIVES"):])
        self.assertIn("DIPOLE = 0.1234 0.5678 0.9101112\n", biased)
        self.assertIn(" 0.000000000000 0.000000000000\n= 0.000000000000", biased)

    def test_no_dummy_derivatives_added(self):
        raw, _, _ = fixture_output()
        result = adapter.RrmResult(raw, 4)
        eonly = result.biased_text(.1)
        self.assertEqual(raw[raw.index("GRADIENT"):], eonly[eonly.index("GRADIENT"):])
        egonly = result.biased_text(.1, np.ones((4, 3)))
        self.assertEqual(raw[raw.index("HESSIAN"):], egonly[egonly.index("HESSIAN"):])

    def test_crlf_preserved(self):
        raw, _, _ = fixture_output()
        raw = raw.replace("\n", "\r\n")
        result = adapter.RrmResult(raw, 4)
        biased = result.biased_text(.1, np.zeros((4, 3)), np.zeros((12, 12)))
        self.assertNotIn("\n", biased.replace("\r\n", ""))


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.basename = os.path.join(self.directory.name, "mock")
        adapter.atomic_write(self.basename + "_INP4GEN.rrm", request_text())
        self.raw, _, _ = fixture_output()
        self.backend_called = False

    def tearDown(self):
        self.directory.cleanup()

    def mock_backend(self, command):
        self.assertEqual(command, ["mock-grrm2xtb", self.basename])
        self.backend_called = True
        adapter.atomic_write(self.basename + "_OUT4GEN.rrm", self.raw)
        return 0

    def config(self, enabled=True):
        configuration = {"enabled": enabled, "indices_1based": [1,2,3,4],
                         "k_kj_mol": 100., "target_deg": 20., "mode": "cosine"}
        adapter.atomic_write(self.basename + ".bias.json", json.dumps(configuration))
        return configuration

    def invoke(self):
        with mock.patch.object(adapter.subprocess, "call", side_effect=self.mock_backend):
            return adapter.run(self.basename, backend="mock-grrm2xtb")

    def trace(self):
        return json.loads(adapter._read(self.basename + ".bias.trace.jsonl").splitlines()[-1])

    def test_no_config_backend_output_unchanged(self):
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(adapter._read(self.basename + "_OUT4GEN.rrm"), self.raw)
        self.assertEqual(adapter._read(self.basename + "_OUT4GEN.unbiased.rrm"), self.raw)
        self.assertFalse(self.trace()["bias_enabled"])

    def test_disabled_backend_output_unchanged(self):
        self.config(enabled=False)
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(adapter._read(self.basename + "_OUT4GEN.rrm"), self.raw)
        self.assertAlmostEqual(self.trace()["phi_deg"], 90.)
        self.assertFalse(self.trace()["bias_enabled"])

    def test_bias_all_requested_derivatives(self):
        self.config()
        self.assertEqual(self.invoke(), 0)
        torsion = adapter._load_module()
        bias_e, bias_g, bias_h = torsion.energy_gradient_hessian(
            COORDS/adapter.BOHR_TO_ANGSTROM, [0,1,2,3],
            100./adapter.HARTREE_TO_KJ_MOL, np.radians(20.), potential="cosine")
        parsed = adapter.RrmResult(adapter._read(self.basename + "_OUT4GEN.rrm"), 4)
        original = adapter.RrmResult(self.raw, 4)
        self.assertAlmostEqual(parsed.energy, original.energy + bias_e, places=13)
        np.testing.assert_allclose(parsed.gradient, original.gradient + bias_g, atol=1.e-15)
        np.testing.assert_allclose(parsed.hessian, original.hessian + bias_h, rtol=1.e-9, atol=5.e-10)
        self.assertEqual(adapter._read(self.basename + "_OUT4GEN.unbiased.rrm"), self.raw)
        self.assertEqual(self.trace()["evaluation"], 1)
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.trace()["evaluation"], 2)
        self.assertEqual(self.trace()["task_evaluation"], 2)

    def test_energy_task_untouched_derivatives(self):
        self.config()
        adapter.atomic_write(self.basename + "_INP4GEN.rrm", request_text("ENERGY"))
        self.assertEqual(self.invoke(), 0)
        changed = adapter._read(self.basename + "_OUT4GEN.rrm")
        self.assertEqual(self.raw[self.raw.index("GRADIENT"):], changed[changed.index("GRADIENT"):])

    def test_external_and_frozen_rejected_before_backend(self):
        self.config()
        for request in (request_text(nfrozen=1), request_text(nactive=3)):
            adapter.atomic_write(self.basename + "_INP4GEN.rrm", request)
            with self.assertRaises(adapter.InterfaceError):
                self.invoke()
            self.assertFalse(self.backend_called)

    def test_backend_failure_propagated(self):
        self.config()
        with mock.patch.object(adapter.subprocess, "call", return_value=17):
            self.assertEqual(adapter.run(self.basename, backend="mock-grrm2xtb"), 17)
        self.assertFalse(os.path.exists(self.basename + "_OUT4GEN.rrm"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
