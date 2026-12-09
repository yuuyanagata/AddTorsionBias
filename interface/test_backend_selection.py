"""Portable executable selection without quantum-chemistry programs."""
import os
import tempfile
import unittest
from unittest import mock
import grrm_xtb_bias as base
import rotated_grrm2xtb as rotated
from test_grrm_xtb_bias import request_text, fixture_output

class BackendSelectionTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory()
        self.job=os.path.join(self.folder.name,'example')
        self.request=request_text()
        base.atomic_write(self.job+'_INP4GEN.rrm',self.request)
    def tearDown(self):self.folder.cleanup()
    def run_base(self,environment,expected):
        def backend(command):
            self.assertEqual(command,[expected,self.job])
            base.atomic_write(self.job+'_OUT4GEN.rrm',fixture_output()[0])
            return 0
        with mock.patch.dict(os.environ,environment,clear=True), mock.patch.object(base.subprocess,'call',side_effect=backend):
            self.assertEqual(base.run(self.job),0)
    def test_general_adapter_finds_executable_on_PATH(self):
        self.run_base({},'grrm2xtb')
    def test_general_adapter_accepts_explicit_environment_path(self):
        self.run_base({'GRRM_XTB_BACKEND':'/opt/backend/grrm2xtb'},'/opt/backend/grrm2xtb')
    def test_rotation_adapter_finds_executable_on_PATH_and_restores_input(self):
        with mock.patch.dict(os.environ,{},clear=True), mock.patch.object(rotated.subprocess,'call',return_value=19) as call:
            self.assertEqual(rotated.run(self.job),19)
            call.assert_called_once_with(['grrm2xtb',self.job])
        self.assertEqual(base._read(self.job+'_INP4GEN.rrm'),self.request)
    def test_rotation_adapter_accepts_environment_path_and_restores_input(self):
        with mock.patch.dict(os.environ,{'GRRM_XTB_ORIGINAL_BACKEND':'/opt/backend/grrm2xtb'},clear=True), mock.patch.object(rotated.subprocess,'call',return_value=19) as call:
            self.assertEqual(rotated.run(self.job),19)
            call.assert_called_once_with(['/opt/backend/grrm2xtb',self.job])
        self.assertEqual(base._read(self.job+'_INP4GEN.rrm'),self.request)

if __name__=='__main__':unittest.main()
