"""A Cartesian dihedral bias with exact first and second derivatives.

Coordinates: bohr; energy: hartree; angles: radians. Atom indices are zero based.
The Hessian has atom-major Cartesian ordering (x0,y0,z0,x1,y1,z1,...).
Only NumPy and the Python standard library are required.
"""

import math
from typing import Sequence, Tuple

import numpy as np


class DegenerateTorsionError(ValueError):
    """The axis has zero length or one dihedral-defining plane is collinear."""


class NonDifferentiableBiasError(ValueError):
    """A wrapped local restraint was evaluated at its antipodal branch cut."""


def _wrap_angle(angle):
    """Principal angle in [-pi,pi], compatible with Python 3.6."""
    return math.atan2(math.sin(angle), math.cos(angle))


class _Jet:
    """A scalar value, gradient and Hessian, propagated by the chain rule."""

    __slots__ = ("value", "gradient", "hessian")

    def __init__(self, value: float, gradient: np.ndarray, hessian: np.ndarray):
        self.value = float(value)
        self.gradient = gradient
        self.hessian = hessian

    @classmethod
    def variable(cls, value: float, component: int, ndim: int = 12):
        gradient = np.zeros(ndim)
        gradient[component] = 1.0
        return cls(value, gradient, np.zeros((ndim, ndim)))

    def __add__(self, other):
        if isinstance(other, _Jet):
            return _Jet(self.value + other.value,
                        self.gradient + other.gradient,
                        self.hessian + other.hessian)
        return _Jet(self.value + float(other), self.gradient, self.hessian)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.value, -self.gradient, -self.hessian)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, _Jet):
            coefficient = float(other)
            return _Jet(self.value * coefficient,
                        self.gradient * coefficient,
                        self.hessian * coefficient)
        return _Jet(
            self.value * other.value,
            self.gradient * other.value + other.gradient * self.value,
            self.hessian * other.value + other.hessian * self.value
            + np.outer(self.gradient, other.gradient)
            + np.outer(other.gradient, self.gradient),
        )

    __rmul__ = __mul__

    def _unary(self, value: float, derivative: float, second_derivative: float):
        return _Jet(value,
                    derivative * self.gradient,
                    derivative * self.hessian
                    + second_derivative * np.outer(self.gradient, self.gradient))

    def reciprocal(self):
        inverse = 1.0 / self.value
        return self._unary(inverse, -inverse**2, 2.0 * inverse**3)

    def __truediv__(self, other):
        if isinstance(other, _Jet):
            return self * other.reciprocal()
        return self * (1.0 / float(other))

    def sqrt(self):
        root = math.sqrt(self.value)
        return self._unary(root, 0.5 / root, -0.25 / (self.value * root))

    def cos(self):
        return self._unary(math.cos(self.value), -math.sin(self.value),
                           -math.cos(self.value))


def _atan2(y: _Jet, x: _Jet) -> _Jet:
    """Second-order atan2 chain rule; the returned local derivatives are exact."""
    radius_squared = x.value**2 + y.value**2
    radius_fourth = radius_squared**2
    fx = -y.value / radius_squared
    fy = x.value / radius_squared
    fxx = 2.0 * x.value * y.value / radius_fourth
    fyy = -fxx
    fxy = (y.value**2 - x.value**2) / radius_fourth
    return _Jet(
        math.atan2(y.value, x.value),
        fx * x.gradient + fy * y.gradient,
        fx * x.hessian + fy * y.hessian
        + fxx * np.outer(x.gradient, x.gradient)
        + fyy * np.outer(y.gradient, y.gradient)
        + fxy * (np.outer(x.gradient, y.gradient)
                 + np.outer(y.gradient, x.gradient)),
    )


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _subtract(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _validate(coords, indices):
    xyz = np.asarray(coords, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] < 4:
        raise ValueError("coords must have shape (N,3), with N >= 4")
    if not np.all(np.isfinite(xyz)):
        raise ValueError("coords must contain finite values")
    if len(indices) != 4:
        raise ValueError("indices must contain four distinct zero-based atom indices")
    atoms = tuple(indices)
    if any(isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer))
           for a in atoms):
        raise ValueError("indices must be integers")
    atoms = tuple(int(a) for a in atoms)
    if len(set(atoms)) != 4 or any(a < 0 or a >= len(xyz) for a in atoms):
        raise ValueError("indices must be distinct and lie within coords")
    selected = xyz[np.asarray(atoms)]
    b1, b2, b3 = selected[1:] - selected[:-1]
    lengths = np.linalg.norm([b1, b2, b3], axis=1)
    if min(lengths) <= 1e-12:
        raise DegenerateTorsionError("A dihedral-defining bond has zero length")
    sin1 = np.linalg.norm(np.cross(b1, b2)) / (lengths[0] * lengths[1])
    sin2 = np.linalg.norm(np.cross(b2, b3)) / (lengths[1] * lengths[2])
    if min(sin1, sin2) <= 1e-10:
        raise DegenerateTorsionError("A dihedral-defining plane is collinear")
    return xyz, atoms, selected


def torsion_angle(coords, indices: Sequence[int]) -> float:
    """Return the signed i-j-k-l torsion in [-pi,pi], in radians.

    Let u point from j to k. Project vectors (r_i-r_j) and (r_l-r_k)
    perpendicular to u to obtain v and w. Then phi=atan2(u dot (v cross w),
    v dot w). Thus positive phi is a right-hand rotation from v to w about
    the j->k axis. This convention is explicit and independent of software
    conventions or any assignment of an axial R/S stereodescriptor.
    """
    _, _, xyz = _validate(coords, indices)
    b1, b2, b3 = xyz[1:] - xyz[:-1]
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    return float(math.atan2(np.dot(np.cross(n1, n2), b2 / np.linalg.norm(b2)),
                            np.dot(n1, n2)))


def _torsion_jet(selected):
    r = [[_Jet.variable(selected[a, c], 3 * a + c) for c in range(3)]
         for a in range(4)]
    b1, b2, b3 = [_subtract(r[a + 1], r[a]) for a in range(3)]
    n1, n2 = _cross(b1, b2), _cross(b2, b3)
    axis_length = _dot(b2, b2).sqrt()
    x = _dot(n1, n2)
    y = _dot(_cross(n1, n2), b2) / axis_length
    return _atan2(y, x)


def _signed_exp(log_magnitude, sign):
    """Scale Gaussian terms without premature underflow of their derivatives."""
    if sign == 0.0:
        return 0.0
    return math.copysign(math.exp(log_magnitude), sign)


def _periodic_gaussian(delta, strength, width):
    """Return V,V',V'' for H sum_m exp[-(delta+2*pi*m)^2/(2*sigma^2)].

    For sigma<=1, five images suffice uniformly for |delta|<=pi: the nearest
    omitted image is at least 5*pi away, so omitted angular derivatives through
    order two are bounded by 1e-50*H. For sigma>1, Poisson summation gives
    H*sigma/sqrt(2*pi)*(1+2*sum_n exp[-sigma^2*n^2/2]*cos(n*delta)). Twelve
    harmonics bound the omitted E/G/H angular tails below 1e-33*H uniformly.
    These truncation bounds are far below double-precision roundoff; work never
    increases for a broad hill. Image evaluation uses logs to retain derivatives
    even when an individual Gaussian energy would underflow first.
    """
    if strength == 0.0:
        return 0.0, 0.0, 0.0
    log_strength, log_width = math.log(strength), math.log(width)
    if width <= 1.0:
        values, firsts, seconds = [], [], []
        for image in range(-2, 3):
            z = (delta + 2.0 * math.pi * image) / width
            square = z * z
            if not math.isfinite(square):
                # The quadratic exponent dominates every finite log prefactor.
                continue
            log_energy = log_strength - 0.5 * square
            values.append(math.exp(log_energy))
            firsts.append(_signed_exp(log_energy + math.log(abs(z)) - log_width, -z)
                          if z else 0.0)
            factor = square - 1.0
            seconds.append(_signed_exp(log_energy + math.log(abs(factor)) - 2.0 * log_width, factor)
                           if factor else 0.0)
        return math.fsum(values), math.fsum(firsts), math.fsum(seconds)
    values, firsts, seconds = [1.0], [], []
    for harmonic in range(1, 13):
        z = width * harmonic
        damping = math.exp(-0.5 * z * z)
        angle = harmonic * delta
        values.append(2.0 * damping * math.cos(angle))
        firsts.append(-2.0 * harmonic * damping * math.sin(angle))
        seconds.append(-2.0 * harmonic * harmonic * damping * math.cos(angle))
    log_prefactor = log_strength + log_width - 0.5 * math.log(2.0 * math.pi)
    totals = [math.fsum(values), math.fsum(firsts), math.fsum(seconds)]
    return tuple(_signed_exp(log_prefactor + math.log(abs(value)), value)
                 if value else 0.0 for value in totals)


def _additional_shape(delta, strength, potential, width):
    """Scalar shape derivatives; Cartesian propagation remains exact AD."""
    if potential == "pseudohuber":
        if abs(abs(delta) - math.pi) <= 1e-8:
            raise NonDifferentiableBiasError(
                "Wrapped pseudohuber torsion has no derivative at +/-pi from target"
            )
        if strength == 0.0:
            return 0.0, 0.0, 0.0
        radius = math.hypot(delta, width)
        ratio = width / radius
        # Equivalent to T*(hypot(delta,a)-a), avoiding cancellation near zero
        # and overflow of hypot(delta,a)+a for very broad local restraints.
        value = strength * (abs(delta) / radius) * abs(delta) / (1.0 + ratio)
        first = strength * (delta / radius)
        second = strength * ratio * ratio / radius
        return value, first, second
    if potential == "gaussian":
        return _periodic_gaussian(delta, strength, width)
    if abs(delta) >= width or strength == 0.0:
        return 0.0, 0.0, 0.0
    scaled = delta / width
    support = max(0.0, 1.0 - scaled * scaled)
    value = strength * support * support * support
    first = strength * (-6.0 * scaled * support * support) / width
    second = strength * (-6.0 * support * (1.0 - 5.0 * scaled * scaled)) / width / width
    return value, first, second


def energy_gradient_hessian(
    coords,
    indices: Sequence[int],
    k_hartree: float,
    target_rad: float,
    *,
    potential: str = "cosine",
    width_rad=None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate a torsion bias and exact Cartesian derivatives.

    Default: V=K[1-cos(phi-target)]. The periodic cosine is smooth through
    +/-pi and has curvature K at its minimum. Optional ``potential='harmonic'``
    uses V=K/2 * wrap(phi-target)^2. That alternative is continuous but has a
    cusp at the antipodal angle; this function raises there (within 1e-8 rad).

    Additional modes require finite positive ``width_rad``: pseudohuber uses
    V=T*(hypot(wrap(phi-target),a)-a), with K=T and width=a; gaussian is the
    POSITIVE periodic hill H*sum_m exp[-(phi-target+2*pi*m)^2/(2*sigma^2)], with
    K=H and width=sigma; polynomial is the compact POSITIVE hill
    H*max(0,1-(wrap(phi-target)/w)^2)^3, with K=H and 0<width=w<pi. Thus target
    is a hill CENTER for gaussian/polynomial, not a desired minimum. Polynomial
    is C2 at its support boundary. Pseudohuber rejects the antipodal branch cut,
    like harmonic. Cosine/harmonic reject an extraneous width parameter.

    ``gradient`` is dV/dR, not force; force=-gradient. Returned arrays have
    shapes (N,3) and (3N,3N). Derivatives are hartree/bohr and hartree/bohr^2.
    No finite differences are used inside this calculation.
    """
    xyz, atoms, selected = _validate(coords, indices)
    strength = float(k_hartree)
    target = float(target_rad)
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("k_hartree must be finite and nonnegative")
    if not math.isfinite(target):
        raise ValueError("target_rad must be finite")
    if potential not in ("cosine", "harmonic", "pseudohuber", "gaussian", "polynomial"):
        raise ValueError("potential must be 'cosine', 'harmonic', 'pseudohuber', 'gaussian', or 'polynomial'")
    width = None
    if potential in ("cosine", "harmonic"):
        if width_rad is not None:
            raise ValueError("width_rad is not used by cosine/harmonic")
    else:
        try:
            if isinstance(width_rad, (bool, np.bool_)):
                raise ValueError("Boolean width")
            width = float(width_rad)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("width_rad must be finite and positive for " + potential)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError("width_rad must be finite and positive for " + potential)
        if potential == "polynomial" and width >= math.pi:
            raise ValueError("polynomial width_rad must be smaller than pi")
    target = _wrap_angle(target)
    phi = _torsion_jet(selected)
    delta = phi - target
    if potential == "cosine":
        bias = strength * (1.0 - delta.cos())
    elif potential == "harmonic":
        wrapped = _wrap_angle(delta.value)
        if abs(abs(wrapped) - math.pi) <= 1e-8:
            raise NonDifferentiableBiasError(
                "Wrapped harmonic torsion has no derivative at +/-pi from target"
            )
        delta = _Jet(wrapped, delta.gradient, delta.hessian)
        bias = 0.5 * strength * delta * delta
    else:
        try:
            value, first, second = _additional_shape(_wrap_angle(delta.value), strength, potential, width)
            if not all(math.isfinite(number) for number in (value, first, second)):
                raise ValueError("Bias E/G/H exceeds floating-point range")
            bias = phi._unary(value, first, second)
        except OverflowError:
            raise ValueError("Bias E/G/H exceeds floating-point range")
    if not (math.isfinite(bias.value) and np.isfinite(bias.gradient).all()
            and np.isfinite(bias.hessian).all()):
        raise ValueError("Bias E/G/H exceeds floating-point range")
    gradient = np.zeros(xyz.shape)
    hessian = np.zeros((xyz.size, xyz.size))
    gradient[np.asarray(atoms)] = bias.gradient.reshape((4, 3))
    components = np.asarray([3 * atom + c for atom in atoms for c in range(3)])
    hessian[np.ix_(components, components)] = bias.hessian
    return bias.value, gradient, hessian
