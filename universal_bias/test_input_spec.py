"""Regression checks for lossless native GRRM preprocessing and strict CVs."""

import unittest

from input_spec import InputSpecError, UnsupportedInputError, parse_input


GEOMETRY = ("C 1.000000 0.0 0.0\n"
            "C 0.000000 0.0 0.0\n"
            "C 0.000000 0.0 2.0\n"
            "C 1.000000 1.0 2.0\n")
NATIVE = ("%link=gaussian\n# MIN/HF/STO-3G\n\n0 1\n" + GEOMETRY
          + "Options\nOpt=Tight\nAdd Interaction\nGAMMA = 100\nEND\nMinFC=10\n")


def with_bias(body, native=NATIVE):
    return native + "AddTorsionBias\n" + body + "\nEND\n"


class InputSpecTests(unittest.TestCase):
    def test_no_custom_block_is_byte_identical(self):
        result = parse_input(NATIVE)
        self.assertEqual(result["native_text"], NATIVE)
        self.assertIsNone(result["backend"])
        self.assertEqual(result["biases"], [])
        self.assertEqual((result["charge"], result["multiplicity"], result["natom"]), (0, 1, 4))
        self.assertEqual(result["symbols"], ["C"] * 4)
        self.assertEqual(result["coords_angstrom"][3], [1., 1., 2.])

    def test_multiple_terms_default_mode_and_fortran_numbers(self):
        result = parse_input(with_bias("Dihedral 1 2 3 4 K=4D3 Target=140\n"
                                      "Dihedral 4 3 2 1 Target=-6e1 Mode=Harmonic K=20"))
        self.assertEqual(result["native_text"], NATIVE)
        self.assertEqual(result["biases"], [
            {"indices_1based": [1, 2, 3, 4], "k_kj_mol": 4000., "target_deg": 140., "mode": "cosine", "enabled": True},
            {"indices_1based": [4, 3, 2, 1], "k_kj_mol": 20., "target_deg": -60., "mode": "harmonic", "enabled": True}])

    def test_case_spacing_and_disabled_records(self):
        result = parse_input(with_bias("! Whole-line comment\n# Another comment\n"
                                      "dihedral 1 2 3 4 k = 0 target = 500 mode = COSINE\n"
                                      "ENABLED = FALSE"))
        self.assertFalse(result["biases"][0]["enabled"])
        self.assertEqual(result["biases"][0]["target_deg"], 500.)
        self.assertEqual(parse_input(with_bias("Enabled=false"))["biases"], [])
        self.assertEqual(parse_input(with_bias(""))["biases"], [])

    def test_old_modes_keep_exact_schema_and_reject_width(self):
        for spelling, canonical in (("Cosine", "cosine"), ("HARMONIC", "harmonic")):
            body = "Dihedral 1 2 3 4 K=20 Target=-60 Mode=" + spelling
            result = parse_input(with_bias(body))
            self.assertEqual(result["biases"], [{"indices_1based": [1, 2, 3, 4],
                "k_kj_mol": 20., "target_deg": -60., "mode": canonical, "enabled": True}])
            self.assertEqual(result["native_text"], NATIVE)
            for width in ("30", "nan"):
                for enabled in ("Enabled=true\n", "Enabled=false\n"):
                    with self.subTest(mode=spelling, width=width, enabled=enabled), self.assertRaisesRegex(
                            InputSpecError, "Width is not allowed"):
                        parse_input(with_bias(enabled + body + " Width=" + width))
        with self.assertRaisesRegex(InputSpecError, "Width is not allowed"):
            parse_input(with_bias("Dihedral 1 2 3 4 K=20 Target=0 Width=30"))

    def test_width_modes_case_insensitive_and_fortran_width(self):
        for spelling, canonical in (("pSeUdOhUbEr", "pseudohuber"),
                                    ("GAUSSIAN", "gaussian"), ("Polynomial", "polynomial")):
            body = "Dihedral 1 2 3 4 wiDth=3d1 Target=-6D1 mode=" + spelling + " K=2D1"
            result = parse_input(with_bias(body))
            self.assertEqual(result["native_text"], NATIVE)
            self.assertEqual(result["biases"], [{"indices_1based": [1, 2, 3, 4],
                "k_kj_mol": 20., "target_deg": -60., "mode": canonical,
                "enabled": True, "width_deg": 30.}])

    def test_width_modes_preserve_crlf_native_text_and_disabled_terms(self):
        native = NATIVE.replace("\n", "\r\n")
        text = native + ("AddTorsionBias\r\nEnabled=false\r\n"
            "Dihedral 1 2 3 4 K=0 Target=500 Mode=Gaussian Width=2D2\r\nEND")
        result = parse_input(text)
        self.assertEqual(result["native_text"], native)
        self.assertFalse(result["biases"][0]["enabled"])
        self.assertEqual(result["biases"][0]["width_deg"], 200.)
        self.assertEqual(result["biases"][0]["target_deg"], 500.)

    def test_width_modes_require_width_even_when_disabled(self):
        for mode in ("PseudoHuber", "Gaussian", "Polynomial"):
            for enabled in ("Enabled=true\n", "Enabled=false\n"):
                with self.subTest(mode=mode, enabled=enabled), self.assertRaisesRegex(
                        InputSpecError, "requires Width"):
                    parse_input(with_bias(enabled + "Dihedral 1 2 3 4 K=20 Target=0 Mode=" + mode))

    def test_width_finite_positive_and_polynomial_limit(self):
        invalid_widths = ("0", "-0", "-1", "nan", "+inf", "-Infinity", "1D999", "1d-999", "nonsense")
        for mode in ("PseudoHuber", "Gaussian", "Polynomial"):
            for width in invalid_widths:
                with self.subTest(mode=mode, width=width), self.assertRaises(InputSpecError):
                    parse_input(with_bias("Enabled=false\nDihedral 1 2 3 4 K=20 Target=0 Mode="
                                          + mode + " Width=" + width))
        for width in ("180", "1.8D2", "180.0000001", "360"):
            with self.subTest(width=width), self.assertRaisesRegex(InputSpecError, "smaller than 180"):
                parse_input(with_bias("Dihedral 1 2 3 4 K=20 Target=0 Mode=Polynomial Width=" + width))
        for mode in ("PseudoHuber", "Gaussian"):
            for width in ("180", "360", "1D4"):
                bias = parse_input(with_bias("Dihedral 1 2 3 4 K=20 Target=0 Mode="
                                              + mode + " Width=" + width))["biases"][0]
                self.assertGreaterEqual(bias["width_deg"], 180.)
        for width in ("0.000001", "179.999999999"):
            self.assertGreater(parse_input(with_bias(
                "Dihedral 1 2 3 4 K=20 Target=0 Mode=Polynomial Width=" + width))["biases"][0]["width_deg"], 0.)

    def test_width_is_part_of_duplicate_identity(self):
        for mode in ("PseudoHuber", "Gaussian", "Polynomial"):
            first = "Dihedral 1 2 3 4 K=20 Target=0 Mode=" + mode + " Width=30"
            second = "Dihedral 1 2 3 4 K=2D1 Target=0.0 Mode=" + mode.lower() + " Width=3D1"
            for enabled in ("Enabled=true\n", "Enabled=false\n"):
                with self.subTest(mode=mode, enabled=enabled), self.assertRaisesRegex(
                        InputSpecError, "Duplicate Dihedral bias"):
                    parse_input(with_bias(enabled + first + "\n" + second))
            result = parse_input(with_bias(first + "\n" + second.replace("Width=3D1", "Width=45")))
            self.assertEqual([bias["width_deg"] for bias in result["biases"]], [30., 45.])

    def test_width_modes_do_not_weaken_other_validation(self):
        for mode in ("PseudoHuber", "Gaussian", "Polynomial"):
            body = "Dihedral 1 2 3 4 K=20 Target=0 Mode=" + mode + " Width=30"
            invalid = (body + " WIDTH=45", body + " Widht=45", body.replace("K=20", "K=-1"),
                       body.replace("K=20", "K=nan"), body.replace("Target=0", "Target=nan"),
                       body.replace("1 2 3 4", "1 2 3 5"))
            for term in invalid:
                with self.subTest(mode=mode, term=term), self.assertRaises(InputSpecError):
                    parse_input(with_bias("Enabled=false\n" + term))
        for alias in ("Pseudo-Huber", "pseudo_huber", "Gauss", "Poly"):
            with self.subTest(alias=alias), self.assertRaisesRegex(InputSpecError, "Mode must be"):
                parse_input(with_bias("Dihedral 1 2 3 4 K=20 Target=0 Width=30 Mode=" + alias))

    def test_crlf_native_blocks_and_no_final_newline_preserved(self):
        native = NATIVE.replace("\n", "\r\n")
        suffix = "Second Input\r\n# HF/STO-3G\r\n0 3\r\nEND\r\n"
        custom = "aDdToRsIoNbIaS\r\nDihedral 1 2 3 4 K=20 Target=30\r\neNd\r\n"
        result = parse_input(native + custom + suffix)
        self.assertEqual(result["native_text"], native + suffix)
        result = parse_input(NATIVE + "AddTorsionBias\nDihedral 1 2 3 4 K=20 Target=30\nEND")
        self.assertEqual(result["native_text"], NATIVE)

    def test_reactant_and_native_end_preserved(self):
        native = ("%link=orca\n# DS-AFIR\n\n-1 2\n" + GEOMETRY
                  + "Reactant\n" + GEOMETRY + "Options\n"
                  + "Add Interaction\nGAMMA = 200\nEND\nSecond Input\n# HF/STO-3G\n-1 4\nEND\n")
        result = parse_input(with_bias("Dihedral 1 2 3 4 K=20 Target=30", native))
        self.assertEqual(result["native_text"], native)
        self.assertEqual(result["native_text"].count("END\n"), 2)
        self.assertEqual((result["charge"], result["multiplicity"]), (-1, 2))
        self.assertEqual(result["natom"], 4)

    def test_native_orca_route_and_part_numbers_unchanged(self):
        native = NATIVE.replace("%link=gaussian", "%link=orca").replace("# MIN/HF/STO-3G", "# MIN")
        native = native.replace("C 1.000000 0.0 0.0\n", "C 1.000000 0.0 0.0 1\n")
        result = parse_input(with_bias("Dihedral 1 2 3 4 K=1 Target=0", native))
        self.assertEqual(result["native_text"], native)
        self.assertEqual(result["coords_angstrom"][0], [1., 0., 0.])

    def test_duplicate_settings_and_exact_terms_rejected(self):
        invalid = ["Enabled=true\nEnabled=false",
                   "Dihedral 1 2 3 4 K=1 K=2 Target=0",
                   "Dihedral 1 2 3 4 K=1 Target=0 TARGET=10",
                   "Dihedral 1 2 3 4 K=1 Target=0 Mode=Cosine mode=Harmonic",
                   "Dihedral 1 2 3 4 K=1 Target=0\nDihedral 1 2 3 4 K=1.0 Target=0.0 Mode=COSINE"]
        for body in invalid:
            with self.subTest(body=body), self.assertRaises(InputSpecError):
                parse_input(with_bias(body))
        # Distinct potentials on one CV may intentionally form a sum.
        result = parse_input(with_bias("Dihedral 1 2 3 4 K=1 Target=0\nDihedral 1 2 3 4 K=2 Target=90"))
        self.assertEqual(len(result["biases"]), 2)

    def test_unknown_keys_and_bad_tokens_rejected(self):
        invalid = ["Enabled=1", "Enabled=yes", "Force=2",
                   "Distance 1 2 K=20 Target=2", "Dihedral 1 2 3 4 K=1",
                   "Dihedral 1 2 3 4 Target=0", "Dihedral 1 2 3 4 K=1 Target=0 Strength=20",
                   "Dihedral 1 2 3 4 K=1 Target=0 Mode=Periodic",
                   "Dihedral 1 2 3 4 K=1 Target=0 garbage",
                   "Dihedral 1 2 3 4 K=1 Target=0 ! inlinecomment",
                   "Dihedral 1 2 3 4 K=1 Target=0 Enabled=false"]
        for body in invalid:
            with self.subTest(body=body), self.assertRaises(InputSpecError):
                parse_input(with_bias(body))

    def test_nonfinite_numbers_and_bad_indices_rejected_even_disabled(self):
        invalid = ["Dihedral 1 2 3 4 K=-1 Target=0", "Dihedral 1 2 3 4 K=NaN Target=0",
                   "Dihedral 1 2 3 4 K=Infinity Target=0", "Dihedral 1 2 3 4 K=1e999 Target=0",
                   "Dihedral 1 2 3 4 K=1 Target=nan", "Dihedral 1 2 3 4 K=1 Target=-inf",
                   "Dihedral 0 2 3 4 K=1 Target=0", "Dihedral 1 2 3 3 K=1 Target=0",
                   "Dihedral 1 2 3 5 K=1 Target=0", "Dihedral 1.0 2 3 4 K=1 Target=0"]
        for body in invalid:
            with self.subTest(body=body), self.assertRaises(InputSpecError):
                parse_input(with_bias("Enabled=false\n" + body))

    def test_unclosed_nested_duplicate_blocks_rejected(self):
        invalid = [NATIVE + "AddTorsionBias\nDihedral 1 2 3 4 K=1 Target=0\n",
                   with_bias("AddTorsionBias\nDihedral 1 2 3 4 K=1 Target=0"),
                   with_bias("") + "AddTorsionBias\nEND\n", NATIVE + "AddTorsionBias=on\n"]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(InputSpecError):
                parse_input(text)

    def test_custom_backend_is_explicitly_unsupported(self):
        for block in ("Backend\nProgram=Gaussian\nEND\n", "Backend=Gaussian\n"):
            with self.subTest(block=block), self.assertRaises(UnsupportedInputError):
                parse_input(NATIVE + block)

    def test_unsupported_addbias_keyword_is_rejected(self):
        # Unsupported custom headers must fail before GRRM can omit the bias.
        for keyword in ("AddBias", "addbias", "aDdBiAs"):
            for disabled in (False, True):
                unsupported_block = (keyword + "\n" + ("Enabled=false\n" if disabled else "")
                             + "Dihedral 1 2 3 4 K=50 Target=80\nEND\n")
                with self.subTest(keyword=keyword, disabled=disabled), self.assertRaisesRegex(
                        InputSpecError, "AddBias is not supported; use AddTorsionBias"):
                    parse_input(NATIVE + unsupported_block)

    def test_bad_native_geometry_or_state_rejected(self):
        invalid = [NATIVE.replace("# MIN/HF/STO-3G\n\n", "# MIN/HF/STO-3G\n"),
                   NATIVE.replace("0 1\n", "0 0\n"), NATIVE.replace("0 1\n", "0 -1\n"),
                   NATIVE.replace("0 1\n", "0.0 1\n"),
                   NATIVE.replace("C 1.000000 0.0 0.0", "C NaN 0.0 0.0"),
                   NATIVE.replace("C 1.000000 0.0 0.0", "C 1e999 0.0 0.0"),
                   NATIVE.replace("C 1.000000 0.0 0.0", "Xx 1.0 0.0 0.0"),
                   NATIVE.replace("Options\n", "\nOptions\n"),
                   NATIVE + "\x00"]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(InputSpecError):
                parse_input(text)
        with self.assertRaises(TypeError):
            parse_input(NATIVE.encode("ascii"))

    def test_frozen_and_external_mapping_explicitly_unsupported(self):
        for marker in ("Frozen Atoms", "External Atoms"):
            with self.subTest(marker=marker), self.assertRaises(UnsupportedInputError):
                parse_input(NATIVE.replace("Options\n", marker + "\nH 2 2 2\nOptions\n"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
