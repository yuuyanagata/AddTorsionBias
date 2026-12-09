"""Preparation/resume integrity checks; these tests never launch GRRM jobs."""
from __future__ import print_function

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from universal_bias.input_spec import InputSpecError, parse_input
from universal_bias import run as launcher


GEOMETRY = ("C 1.0 0.0 0.0\nC 0.0 0.0 0.0\n"
            "C 0.0 0.0 2.0\nC 1.0 1.0 2.0\n")
GAUSSIAN = ("# MIN/HF/STO-3G\n\n0 1\n" + GEOMETRY
            + "Options\nAdd Interaction\nGAMMA = 100\nEND\nOpt=Tight\n")
BIAS = "AddTorsionBias\nDihedral 1 2 3 4 K=50 Target=80 Mode=Cosine\nEND\n"
ORCA = "%link=orca\n# MIN\n\n0 1\n" + GEOMETRY + "Options\nOrcaProc=2\n"
ORCA_TEMPLATE = b"! HF STO-3G @job\n%pal nprocs 2 end\n* xyz 0 1\n@geometry\n*\n"


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="grrm-launcher-test-")
        self.folder = Path(self.temporary.name)
        self.source_dir = self.folder / "source"
        self.source_dir.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def source(self, name="GaussianJob.com", data=None):
        path = self.source_dir / name
        if data is None:
            data = (GAUSSIAN + BIAS).encode("utf-8")
        path.write_bytes(data)
        return path

    def implementation_copy(self, name="another_installation"):
        destination = self.folder / name
        for relative in ("universal_bias/add_potential.py", "universal_bias/native_io.py",
                         "universal_bias/input_spec.py", "interface/grrm_io.py", "module/torsion_bias.py"):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative).read_bytes())
        return destination

    def test_prepare_preserves_source_and_inserts_hook_outside_native_block(self):
        original = (GAUSSIAN + BIAS).encode("utf-8")
        source = self.source(data=original)
        before = snapshot(self.source_dir)
        destination, base, manifest = launcher.prepare(source)
        self.assertEqual(destination, source.parent / "GaussianJob.run")
        self.assertEqual(base, "GaussianJob")
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual((destination / (base + ".user.com")).read_bytes(), original)
        generated = (destination / (base + ".com")).read_text()
        self.assertNotRegex(generated, r"(?im)^\s*AddTorsionBias\s*$")
        self.assertNotIn("Dihedral", generated)
        self.assertEqual(generated.count("SubAddExPot="), 1)
        self.assertTrue(generated.startswith("# MIN/HF/STO-3G\n\n0 1\n" + GEOMETRY))
        expected_hook = "SubAddExPot=" + str((ROOT / "universal_bias/add_potential.py").resolve()) + "\n"
        self.assertIn("Options\n" + expected_hook + "Add Interaction\nGAMMA = 100\nEND\nOpt=Tight\n", generated)
        self.assertEqual(generated.replace(expected_hook, ""), GAUSSIAN)
        self.assertEqual(manifest["input_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(manifest["source_biases"][0]["indices_1based"], [1, 2, 3, 4])
        # The only newly created files in the source tree belong to the run dir.
        self.assertEqual(before, {key: value for key, value in snapshot(self.source_dir).items()
                                  if not key.startswith("GaussianJob.run")})

    def test_native_input_crlf_and_exact_native_interaction_text(self):
        native = GAUSSIAN.replace("\n", "\r\n")
        spec = parse_input(native + BIAS.replace("\n", "\r\n"))
        generated = launcher.native_input(spec, "/opt/bias/add_potential.py")
        insertion = "SubAddExPot=/opt/bias/add_potential.py\r\n"
        self.assertEqual(generated.replace(insertion, ""), native)
        self.assertIn("Options\r\n" + insertion + "Add Interaction\r\n", generated)
        self.assertNotIn("\n", generated.replace("\r\n", ""))

    def test_no_bias_keeps_gaussian_method_and_adds_native_hook_safely(self):
        generated = launcher.native_input(parse_input(GAUSSIAN), "/opt/bias/hook.py")
        self.assertEqual(generated.replace("SubAddExPot=/opt/bias/hook.py\n", ""), GAUSSIAN)
        no_options = "# FREQ/HF/STO-3G\n\n0 1\n" + GEOMETRY.rstrip("\n")
        generated = launcher.native_input(parse_input(no_options), "/opt/bias/hook.py")
        self.assertEqual(generated, no_options + "\nOptions\nSubAddExPot=/opt/bias/hook.py\n")

    def test_orca_template_copied_same_basename_without_any_edits(self):
        source = self.source("OrcaJob.com", (ORCA + BIAS).encode("ascii"))
        template = source.with_suffix(".inp")
        template.write_bytes(ORCA_TEMPLATE)
        source_before, template_before = source.read_bytes(), template.read_bytes()
        destination, base, manifest = launcher.prepare(source, self.folder / "orca_run")
        self.assertEqual((destination / "OrcaJob.inp").read_bytes(), ORCA_TEMPLATE)
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual(template.read_bytes(), template_before)
        self.assertTrue((destination / "OrcaJob.com").read_text().startswith("%link=orca\n# MIN\n"))
        self.assertEqual(manifest["files_sha256"]["OrcaJob.inp"], hashlib.sha256(ORCA_TEMPLATE).hexdigest())

    def test_missing_orca_template_fails_before_creating_run(self):
        source = self.source("MissingOrca.com", (ORCA + BIAS).encode("ascii"))
        destination = self.folder / "must_not_exist"
        before = snapshot(self.source_dir)
        with self.assertRaisesRegex(InputSpecError, "same-basename template"):
            launcher.prepare(source, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(snapshot(self.source_dir), before)

    def test_new_preparation_refuses_nonempty_directory_and_preserves_every_file(self):
        source = self.source()
        destination = self.folder / "occupied"
        destination.mkdir()
        (destination / "important-results.log").write_bytes(b"must be preserved\n")
        before = snapshot(destination)
        with self.assertRaisesRegex(InputSpecError, "already contains files"):
            launcher.prepare(source, destination)
        self.assertEqual(snapshot(destination), before)
        prepared, _, _ = launcher.prepare(source, self.folder / "prepared")
        before = snapshot(prepared)
        with self.assertRaises(InputSpecError):
            launcher.prepare(source, prepared)
        self.assertEqual(snapshot(prepared), before)

    def test_unchanged_resume_matches_hashes_and_does_not_rewrite_outputs(self):
        source = self.source()
        destination, base, original_manifest = launcher.prepare(source)
        (destination / (base + ".log")).write_bytes(b"existing scientific calculation output\n")
        before = snapshot(destination)
        with mock.patch.object(Path, "write_bytes", side_effect=AssertionError("resume must not write")), \
             mock.patch.object(Path, "write_text", side_effect=AssertionError("resume must not write")):
            resumed, resumed_base, manifest = launcher.prepare(source, destination, resume=True)
        self.assertEqual(resumed, destination)
        self.assertEqual(resumed_base, base)
        self.assertEqual(manifest["files_sha256"], original_manifest["files_sha256"])
        self.assertEqual(snapshot(destination), before)

    def test_source_edit_refuses_resume_without_touching_prepared_inputs(self):
        source = self.source()
        destination, _, _ = launcher.prepare(source)
        before = snapshot(destination)
        source.write_bytes(source.read_bytes().replace(b"Target=80", b"Target=90"))
        with self.assertRaisesRegex(InputSpecError, "changed"):
            launcher.prepare(source, destination, resume=True)
        self.assertEqual(snapshot(destination), before)

    def test_template_edit_or_removal_refuses_resume(self):
        source = self.source("OrcaJob.com", (ORCA + BIAS).encode("ascii"))
        template = source.with_suffix(".inp")
        template.write_bytes(ORCA_TEMPLATE)
        destination, _, _ = launcher.prepare(source)
        before = snapshot(destination)
        template.write_bytes(ORCA_TEMPLATE.replace(b"STO-3G", b"def2-SVP"))
        with self.assertRaisesRegex(InputSpecError, "changed"):
            launcher.prepare(source, destination, resume=True)
        self.assertEqual(snapshot(destination), before)
        template.unlink()
        with self.assertRaisesRegex(InputSpecError, "same-basename template"):
            launcher.prepare(source, destination, resume=True)
        self.assertEqual(snapshot(destination), before)

    def test_prepared_user_native_or_template_edit_refuses_resume(self):
        source = self.source("OrcaJob.com", (ORCA + BIAS).encode("ascii"))
        source.with_suffix(".inp").write_bytes(ORCA_TEMPLATE)
        destination, base, _ = launcher.prepare(source)
        for name in (base + ".user.com", base + ".com", base + ".inp"):
            with self.subTest(name=name):
                path = destination / name
                original = path.read_bytes()
                path.write_bytes(original + b"! tampered\n")
                before = snapshot(destination)
                with self.assertRaisesRegex(InputSpecError, "Prepared input was modified"):
                    launcher.prepare(source, destination, resume=True)
                self.assertEqual(snapshot(destination), before)
                path.write_bytes(original)

    def test_resume_requires_existing_manifest(self):
        source = self.source()
        with self.assertRaisesRegex(InputSpecError, "previously prepared"):
            launcher.prepare(source, self.folder / "new", resume=True)
        self.assertFalse((self.folder / "new").exists())
        occupied = self.folder / "untracked"
        occupied.mkdir()
        (occupied / "old.log").write_text("scientific output")
        before = snapshot(occupied)
        with self.assertRaisesRegex(InputSpecError, "preparation manifest"):
            launcher.prepare(source, occupied, resume=True)
        self.assertEqual(snapshot(occupied), before)

    def test_changed_hook_path_refuses_resume(self):
        source = self.source()
        destination, _, _ = launcher.prepare(source)
        before = snapshot(destination)
        changed_root = self.implementation_copy()
        with mock.patch.object(launcher, "ROOT", changed_root):
            with self.assertRaisesRegex(InputSpecError, "changed"):
                launcher.prepare(source, destination, resume=True)
        self.assertEqual(snapshot(destination), before)

    def test_implementation_source_edit_refuses_resume_without_editing_live_code(self):
        source = self.source()
        standin = self.implementation_copy("standin_installation")
        with mock.patch.object(launcher, "ROOT", standin):
            destination, base, manifest = launcher.prepare(source)
            self.assertEqual(len(manifest["implementation_sha256"]), 5)
            code = standin / "module/torsion_bias.py"
            code.write_bytes(code.read_bytes() + b"\n# simulation of a changed numerical implementation\n")
            before = snapshot(destination)
            with self.assertRaisesRegex(InputSpecError, "Bias implementation changed"):
                launcher.prepare(source, destination, resume=True)
            self.assertEqual(snapshot(destination), before)

    def test_missing_or_altered_manifest_hashes_and_malformed_manifest_fail_clearly(self):
        source = self.source()
        destination, base, _ = launcher.prepare(source)
        manifest_path = destination / (base + ".prepare.json")
        original = json.loads(manifest_path.read_text())
        invalid = []
        no_file_hashes = dict(original)
        no_file_hashes.pop("files_sha256")
        invalid.append(json.dumps(no_file_hashes))
        changed_implementation = dict(original)
        changed_implementation["implementation_sha256"] = {"module/torsion_bias.py": "tampered"}
        invalid.append(json.dumps(changed_implementation))
        changed_file_hashes = dict(original)
        changed_file_hashes["files_sha256"] = {base + ".com": "tampered"}
        invalid.append(json.dumps(changed_file_hashes))
        invalid += ["[]", "{not valid JSON"]
        for contents in invalid:
            with self.subTest(contents=contents):
                manifest_path.write_text(contents)
                before = snapshot(destination)
                with self.assertRaises(InputSpecError):
                    launcher.prepare(source, destination, resume=True)
                self.assertEqual(snapshot(destination), before)

    def test_active_json_adapter_and_existing_hook_are_rejected(self):
        json_adapter = GAUSSIAN + "sublink=/opt/adapter/grrm_xtb_bias.py\n"
        with self.assertRaisesRegex(InputSpecError, "twice"):
            launcher.native_input(parse_input(json_adapter + BIAS), "/opt/bias/hook.py")
        disabled = json_adapter + BIAS.replace("AddTorsionBias\n", "AddTorsionBias\nEnabled=false\n")
        self.assertIn("grrm_xtb_bias.py", launcher.native_input(parse_input(disabled), "/opt/bias/hook.py"))
        native_hook = GAUSSIAN + "subaddexpot = /opt/other/hook.py\n"
        with self.assertRaisesRegex(InputSpecError, "already defines SubAddExPot"):
            launcher.native_input(parse_input(native_hook + BIAS), "/opt/bias/hook.py")

    def test_whitespace_hook_path_bad_basename_and_same_directory_are_rejected(self):
        for hook in ("/opt/space name/hook.py", "/opt/tab\tname/hook.py", "/opt/line\nname/hook.py"):
            with self.subTest(hook=hook), self.assertRaisesRegex(InputSpecError, "whitespace"):
                launcher.native_input(parse_input(GAUSSIAN + BIAS), hook)
        for name in ("bad name.com", "2bad.com", "bad_\N{LATIN SMALL LETTER E WITH ACUTE}.com", ".hidden.com"):
            with self.subTest(name=name):
                source = self.source(name)
                with self.assertRaisesRegex(InputSpecError, "ASCII job basename"):
                    launcher.prepare(source, self.folder / "bad_run")
                self.assertFalse((self.folder / "bad_run").exists())
        source = self.source()
        before = snapshot(self.source_dir)
        with self.assertRaisesRegex(InputSpecError, "must be separate"):
            launcher.prepare(source, self.source_dir)
        self.assertEqual(snapshot(self.source_dir), before)

    def test_multi_surface_rejected_before_run_directory_creation(self):
        native = GAUSSIAN + "Second Input\n# HF/STO-3G\n0 3\nEND\n"
        source = self.source(data=(native + BIAS).encode("ascii"))
        destination = self.folder / "multisurface"
        with self.assertRaisesRegex(InputSpecError, "Multi-surface"):
            launcher.prepare(source, destination)
        self.assertFalse(destination.exists())

    def test_prepare_only_cli_never_invokes_grrm(self):
        source = self.source()
        destination = self.folder / "prepare_only"
        argv = ["run.py", str(source), "--workdir", str(destination), "--prepare-only"]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(launcher.subprocess, "run", side_effect=AssertionError("must not launch a job")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(launcher.main(), 0)
        self.assertIn("PREPARED", output.getvalue())
        manifest = json.loads((destination / "GaussianJob.prepare.json").read_text())
        self.assertEqual(manifest["source_file"], str(source.resolve()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
