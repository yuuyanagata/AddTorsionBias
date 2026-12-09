"""Independent E/G/H, seams and validation tests for added torsion shapes.

Run: python module/test_torsion_modes.py. No output files or QM jobs are made.
Python3.6 and NumPy1.14 compatible.
"""
import math
import unittest

import numpy as np

from torsion_bias import (NonDifferentiableBiasError, energy_gradient_hessian,
                          torsion_angle)


INDICES = (0, 1, 2, 3)


def geometry(phi):
    return np.asarray([[1., 0., 0.], [0., 0., 0.], [0., 0., 2.],
                       [math.cos(phi), math.sin(phi), 2.]])


def independent_angle(coords, indices=INDICES):
    first, left, right, last = coords[np.asarray(indices)]
    axis = right - left
    axis /= np.linalg.norm(axis)
    v, w = first - left, last - right
    v -= v.dot(axis) * axis
    w -= w.dot(axis) * axis
    return math.atan2(np.dot(axis, np.cross(v, w)), np.dot(v, w))


def independent_energy(coords, strength, target, mode, width):
    difference = independent_angle(coords) - target
    delta = (difference + math.pi) % (2. * math.pi) - math.pi
    if mode == "pseudohuber":
        return strength * (math.sqrt(delta * delta + width * width) - width)
    if mode == "polynomial":
        return strength * max(0., 1. - (delta / width)**2)**3
    # Independent direct sum; wide enough that the next terms are >12sigma away.
    limit = int(math.ceil(12. * width / (2. * math.pi))) + 3
    return strength * math.fsum(math.exp(-.5 * ((delta + 2. * math.pi * image) / width)**2)
                               for image in range(-limit, limit + 1))


def difference_gradient(coords, energy, step=1e-5):
    result = np.zeros_like(coords)
    for index in range(coords.size):
        plus, minus = coords.copy(), coords.copy()
        plus.flat[index] += step
        minus.flat[index] -= step
        result.flat[index] = (energy(plus) - energy(minus)) / (2. * step)
    return result


def difference_hessian_energy(coords, energy, step=1e-4):
    result = np.zeros((coords.size, coords.size))
    origin = energy(coords)
    for first in range(coords.size):
        plus, minus = coords.copy(), coords.copy()
        plus.flat[first] += step
        minus.flat[first] -= step
        result[first, first] = (energy(plus) + energy(minus) - 2. * origin) / step**2
        for second in range(first):
            points = [coords.copy() for unused in range(4)]
            for point, sign_a, sign_b in zip(points, (1, 1, -1, -1), (1, -1, 1, -1)):
                point.flat[first] += sign_a * step
                point.flat[second] += sign_b * step
            value = (energy(points[0]) - energy(points[1]) - energy(points[2]) + energy(points[3])) / (4. * step**2)
            result[first, second] = result[second, first] = value
    return result


def angular_derivatives(phi, mode, width, strength=.037, target=0.):
    xyz = geometry(phi)
    value, gradient, hessian = energy_gradient_hessian(xyz, INDICES, strength, target,
                                                      potential=mode, width_rad=width)
    tangent = np.asarray([-math.sin(phi), math.cos(phi), 0.])
    second = np.asarray([-math.cos(phi), -math.sin(phi), 0.])
    first_derivative = float(gradient[3].dot(tangent))
    second_derivative = float(tangent.dot(hessian[9:12, 9:12]).dot(tangent) + gradient[3].dot(second))
    return value, first_derivative, second_derivative


class PotentialShapeTests(unittest.TestCase):
    def test_independent_cartesian_energy_gradient_hessian(self):
        rng = np.random.RandomState(8367)
        cases = [("pseudohuber", .25), ("pseudohuber", 1.8),
                 ("gaussian", .28), ("gaussian", .9), ("gaussian", 1.01),
                 ("gaussian", 3.8), ("polynomial", .75), ("polynomial", 2.7)]
        for mode, width in cases:
            coords = geometry(.7) + rng.normal(size=(4, 3)) * .09
            target = independent_angle(coords) - .27
            strength = .037
            with self.subTest(mode=mode, width=width):
                energy = lambda xyz: independent_energy(xyz, strength, target, mode, width)
                value, gradient, hessian = energy_gradient_hessian(coords, INDICES, strength, target,
                                                                  potential=mode, width_rad=width)
                self.assertAlmostEqual(value, energy(coords), delta=3e-15)
                np.testing.assert_allclose(gradient, difference_gradient(coords, energy), atol=2e-9, rtol=2e-6)
                np.testing.assert_allclose(hessian, difference_hessian_energy(coords, energy), atol=6e-7, rtol=2e-5)
                from_gradient = np.zeros_like(hessian)
                for index in range(coords.size):
                    plus, minus = coords.copy(), coords.copy()
                    plus.flat[index] += 1e-5
                    minus.flat[index] -= 1e-5
                    gp = energy_gradient_hessian(plus, INDICES, strength, target, potential=mode, width_rad=width)[1]
                    gm = energy_gradient_hessian(minus, INDICES, strength, target, potential=mode, width_rad=width)[1]
                    from_gradient[:, index] = ((gp - gm) / 2e-5).ravel()
                np.testing.assert_allclose(hessian, from_gradient, atol=2e-8, rtol=2e-6)

    def test_covariance_translation_rotation_scale_and_spectators(self):
        rng = np.random.RandomState(931)
        rotation, unused = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0.:
            rotation[:, 0] *= -1.
        transform = np.kron(np.eye(4), rotation)
        coords = geometry(1.2) + rng.normal(size=(4, 3)) * .12
        for mode, width in (("pseudohuber", .3), ("gaussian", .6), ("polynomial", 1.5)):
            with self.subTest(mode=mode):
                value, gradient, hessian = energy_gradient_hessian(coords, INDICES, .02, .3, potential=mode, width_rad=width)
                moved = coords.dot(rotation.T) + [2.4, -3.9, 1.5]
                other = energy_gradient_hessian(moved, INDICES, .02, .3, potential=mode, width_rad=width)
                self.assertAlmostEqual(value, other[0], delta=2e-15)
                np.testing.assert_allclose(other[1], gradient.dot(rotation.T), atol=2e-14)
                np.testing.assert_allclose(other[2], transform.dot(hessian).dot(transform.T), atol=2e-13)
                np.testing.assert_allclose(gradient.sum(axis=0), 0., atol=2e-14)
                np.testing.assert_allclose(np.cross(coords, gradient).sum(axis=0), 0., atol=2e-14)
                np.testing.assert_allclose(hessian.dot(np.tile(np.eye(3), (4, 1))), 0., atol=2e-13)
                scaled = energy_gradient_hessian(coords * 2.3, INDICES, .02, .3, potential=mode, width_rad=width)
                self.assertAlmostEqual(value, scaled[0], delta=2e-15)
                np.testing.assert_allclose(scaled[1] * 2.3, gradient, atol=2e-14)
                np.testing.assert_allclose(scaled[2] * 2.3**2, hessian, atol=2e-13)
                full = rng.normal(size=(8, 3))
                selected = (6, 1, 4, 2)
                full[np.asarray(selected)] = coords
                scattered = energy_gradient_hessian(full, selected, .02, .3, potential=mode, width_rad=width)
                components = [3 * atom + axis for atom in selected for axis in range(3)]
                self.assertEqual(value, scattered[0])
                np.testing.assert_array_equal(scattered[1][np.asarray(selected)], gradient)
                np.testing.assert_array_equal(scattered[2][np.ix_(components, components)], hessian)
                self.assertEqual(np.count_nonzero(scattered[1][[0, 3, 5, 7]]), 0)

    def test_gaussian_and_polynomial_periodic_seams(self):
        for mode, width in (("gaussian", .8), ("gaussian", 1.2), ("polynomial", 2.5)):
            for target in (0., .47):
                positive = energy_gradient_hessian(geometry(math.pi), INDICES, .03, target, potential=mode, width_rad=width)
                negative = energy_gradient_hessian(geometry(-math.pi), INDICES, .03, target, potential=mode, width_rad=width)
                for first, second in zip(positive, negative):
                    np.testing.assert_allclose(first, second, atol=2e-14, rtol=1e-13)
                equivalent = energy_gradient_hessian(geometry(.6), INDICES, .03, target + 20 * math.pi,
                                                      potential=mode, width_rad=width)
                original = energy_gradient_hessian(geometry(.6), INDICES, .03, target,
                                                    potential=mode, width_rad=width)
                for first, second in zip(equivalent, original):
                    np.testing.assert_allclose(first, second, atol=2e-14, rtol=1e-12)

    def test_polynomial_support_boundary_is_C2(self):
        width, strength = .9, .025
        for sign in (-1., 1.):
            for phi in (sign * width, sign * (width + 1e-5), sign * math.pi):
                value, gradient, hessian = energy_gradient_hessian(geometry(phi), INDICES, strength, 0.,
                                                                  potential="polynomial", width_rad=width)
                self.assertLess(abs(value), 1e-35)
                self.assertLess(np.max(np.abs(gradient)), 1e-25)
                self.assertLess(np.max(np.abs(hessian)), 1e-14)
            previous = None
            for distance in (1e-2, 1e-4, 1e-6):
                phi = sign * (width - distance)
                observed = angular_derivatives(phi, "polynomial", width, strength)
                x = phi / width
                q = 1. - x * x
                expected = (strength * q**3, -6 * strength * x * q**2 / width,
                            -6 * strength * q * (1. - 5 * x * x) / width**2)
                np.testing.assert_allclose(observed, expected, atol=3e-15, rtol=1e-9)
                if previous is not None:
                    self.assertLess(max(abs(number) for number in observed), previous * .02)
                previous = max(abs(number) for number in observed)

    def test_pseudohuber_torque_saturation_curvature_and_cut(self):
        strength, width = .04, .001
        for phi in (-2.4, -.2, .2, 2.4):
            value, first, second = angular_derivatives(phi, "pseudohuber", width, strength)
            radius = math.hypot(phi, width)
            self.assertAlmostEqual(value, strength * (radius - width), delta=2e-16)
            self.assertAlmostEqual(first, strength * phi / radius, delta=2e-16)
            self.assertAlmostEqual(second, strength * width**2 / radius**3, delta=2e-16)
            self.assertLess(abs(first), strength)
            self.assertGreater(abs(first), .99998 * strength)
        center = angular_derivatives(0., "pseudohuber", width, strength)
        np.testing.assert_allclose(center, (0., 0., strength / width), atol=1e-14)
        for phi in (math.pi, -math.pi, math.pi - 5e-9):
            with self.assertRaises(NonDifferentiableBiasError):
                energy_gradient_hessian(geometry(phi), INDICES, strength, 0., potential="pseudohuber", width_rad=width)
        # The phi representation seam is harmless when it is not the target's antipode.
        energy_gradient_hessian(geometry(-3.13), INDICES, strength, 3.13, potential="pseudohuber", width_rad=width)

    def test_gaussian_broad_hills_and_image_fourier_agreement(self):
        for width in (.03, .2, .999999999, 1., 1.000000001, 1.8, 7., 25.):
            for phi in (0., .37, 2.4, math.pi):
                observed = angular_derivatives(phi, "gaussian", width)
                bound = int(math.ceil(12 * width / (2 * math.pi))) + 3
                rows = []
                for image in range(-bound, bound + 1):
                    y = phi + 2 * math.pi * image
                    exponent = math.exp(-.5 * (y / width)**2)
                    rows.append((exponent, -y / width**2 * exponent,
                                 (y * y / width**4 - 1. / width**2) * exponent))
                expected = tuple(.037 * math.fsum(row[column] for row in rows) for column in range(3))
                np.testing.assert_allclose(observed, expected, atol=3e-14, rtol=2e-12)
        for width, strength in ((1e3, .037), (1e100, .037), (1e300, 1e-300)):
            value, first, second = angular_derivatives(.6, "gaussian", width, strength)
            expected = strength * (width / math.sqrt(2 * math.pi))
            self.assertAlmostEqual(value / expected, 1., delta=2e-13)
            self.assertEqual(first, 0.)
            self.assertEqual(second, 0.)

    def test_gaussian_derivative_does_not_underflow_with_energy(self):
        # exp(-800) underflows, but division by sigma^2 recovers a representable H.
        width = 1e-100
        value, first, second = angular_derivatives(40. * width, "gaussian", width, strength=1.)
        self.assertEqual(value, 0.)
        self.assertLess(first, 0.)
        expected = math.exp(-800. + math.log(1599.) - 2. * math.log(width))
        self.assertGreater(second, 0.)
        self.assertAlmostEqual(second / expected, 1., delta=3e-12)

    def test_input_validation_and_zero_strength(self):
        coords = geometry(.4)
        for mode in ("pseudohuber", "gaussian", "polynomial"):
            for width in (None, 0., -1., float("nan"), float("inf"), True, "bad"):
                with self.assertRaises(ValueError):
                    energy_gradient_hessian(coords, INDICES, .02, 0., potential=mode, width_rad=width)
            for strength, target in ((-.1, 0.), (float("nan"), 0.), (float("inf"), 0.), (.02, float("nan"))):
                with self.assertRaises(ValueError):
                    energy_gradient_hessian(coords, INDICES, strength, target, potential=mode, width_rad=.2)
            value, gradient, hessian = energy_gradient_hessian(coords, INDICES, 0., 0., potential=mode, width_rad=1e-100)
            self.assertEqual(value, 0.)
            self.assertEqual(np.count_nonzero(gradient), 0)
            self.assertEqual(np.count_nonzero(hessian), 0)
        for width in (math.pi, math.pi + .1, 100.):
            with self.assertRaises(ValueError):
                energy_gradient_hessian(coords, INDICES, .02, 0., potential="polynomial", width_rad=width)
        for mode in ("cosine", "harmonic"):
            with self.assertRaises(ValueError):
                energy_gradient_hessian(coords, INDICES, .02, 0., potential=mode, width_rad=.4)
        for mode in ("unknown", "Gaussian", None):
            with self.assertRaises(ValueError):
                energy_gradient_hessian(coords, INDICES, .02, 0., potential=mode, width_rad=.4)
        with self.assertRaisesRegex(ValueError, "floating-point range"):
            energy_gradient_hessian(geometry(0.), INDICES, 1., 0., potential="gaussian", width_rad=1e-300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
