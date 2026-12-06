"""Reproduce the bounds and the finite-size comparisons for the radius in Part V.

The interval calculations concern the proved Lipschitz bound and the explicit
reference function. The Destri–de Vega calculation estimates a cylinder vacuum
contribution. It uses floating point and omits the thermal excited-state trace.
Run with Python, mpmath, NumPy and SciPy.
"""

import math

import numpy as np
from mpmath import iv
from scipy.optimize import brentq
from scipy.special import gammaln, k1


LOG_VERTEX = math.log(2) - np.euler_gamma / 2
LENGTH = 40 / (4 * math.pi * math.exp(-np.euler_gamma / 2))
SHAPES = [(LENGTH, LENGTH), (LENGTH / 2, LENGTH), (2 * LENGTH, LENGTH / 2)]
THRESHOLD = 2**-10


def log_gamma_bounds(x):
    """Interval Stirling inequality on x+8, followed by eight recurrences."""
    y = x + 8
    result = (y - iv.mpf("0.5")) * iv.ln(y) - y + iv.ln(2 * iv.pi) / 2
    result += 1 / (12 * y) + iv.mpf([-1, 0]) / (360 * y**3)
    for j in range(8):
        result -= iv.ln(x + j)
    return result


def verify_aspect_two_interval():
    """Check the shorter rectangle at BW activity 9/32 by interval arithmetic."""
    activity = iv.mpf(9) / 32
    split_time = iv.mpf(2)**-17
    dimension = iv.mpf(17) / 16
    mass_length = 2 * activity * 4 * iv.pi * iv.exp(-iv.euler / 2)
    assert mass_length > iv.mpf("5.29")
    assert 256 * activity * split_time**(1 - dimension / 2) < iv.exp(-iv.mpf("0.5")) / 2
    assert 2 * iv.exp(iv.mpf("0.5")) * activity * split_time**(-dimension / 2) < 486
    assert 128 * activity**2 * split_time**(1 - dimension) < iv.mpf("21.2")

    def log_trace_bound(x):
        shortest = 4 * x / iv.pi * iv.exp(-x) * (iv.sqrt(iv.pi / (2 * x)) + 1 / x)
        others = x * iv.exp(-2 * x) / iv.pi * (24 + 64 / (1 - iv.exp(-x)))
        spin_bound = shortest + others
        return -iv.ln(1 - spin_bound - iv.exp(spin_bound) * spin_bound**2)

    endpoint = 4 * log_trace_bound(iv.mpf("5.29")) + log_trace_bound(iv.mpf("10.58"))
    assert endpoint < iv.mpf("0.121")
    derivative = 64 * (26 * 486 + 106 * iv.mpf("21.2")) + 3500
    assert derivative < 957000
    upper = iv.mpf("0.121") + 957000 * iv.mpf("4.8e-6") / (4 * iv.pi)
    assert upper < iv.ln(1 + iv.sqrt(iv.mpf(2) / 5))
    print("Aspect-ratio-two defect upper bound on the enlarged interval:", upper)


def verify_bounds():
    iv.dps = 35
    verify_aspect_two_interval()
    pi = iv.pi
    length = 40 / (4 * pi * iv.exp(-iv.euler / 2))
    t = iv.mpf(2)**-21
    dimension = iv.mpf(17) / 16
    assert 14 * pi / (3 - 2 * dimension) + 16 * pi < 128
    assert 256 * t**(1 - dimension / 2) < iv.exp(iv.mpf("-0.5")) / 2
    assert 2 * iv.exp(iv.mpf("0.5")) * t**(-dimension / 2) < 7600
    assert 128 * t**(1 - dimension) < 320
    assert length**2 < 19
    assert 8 * 19 * 231520 + 5 * 700 < 36000000
    radius = 4 * pi * (iv.mpf(1) / 1024 - iv.mpf("0.000011")) / 36000000
    assert radius > iv.mpf("3.3e-10")
    print("Certified lower bound for the rectangle radius:", radius)

    def squared_mass_upper(beta):
        d = beta / (4 * pi)
        return 2 * beta * (8 * pi)**(d / (2 - d)) / (1 - d)

    mass_bound = iv.ln(2) / length
    beta_lo, beta_hi = iv.mpf("0.01327516"), iv.mpf("0.01327518")
    assert squared_mass_upper(beta_lo) < mass_bound**2 < squared_mass_upper(beta_hi)
    assert 4 * pi - beta_lo < iv.mpf("12.55310")
    print("The mass inequality fails below a beta between 0.01327516 and 0.01327518.")

    log_vertex = iv.ln(2) - iv.euler / 2
    for j in range(2048):
        d = iv.mpf("0.5") + iv.mpf([j, j + 1]) / 2048
        h = d / 2
        xi = d / (2 - d)
        log_mass = (iv.ln(2) - iv.ln(pi) / 2 + log_gamma_bounds(xi / 2)
                    - log_gamma_bounds((1 + xi) / 2)
                    + (iv.ln(pi) + d * log_vertex + log_gamma_bounds(1 - h)
                       - log_gamma_bounds(h)) / (2 - d))
        assert iv.exp(log_mass) > iv.mpf("5.5")
    assert iv.sqrt(3) * iv.mpf("5.5") > iv.mpf("9.5")

    def bessel_upper(x):
        return iv.exp(-x) * iv.sqrt(pi / (2 * x)) * (1 + 3 / (8 * x))

    def one_species_upper(mass):
        return 4 * mass * length / pi * (
            2 * bessel_upper(length * mass / 2) + bessel_upper(length * mass))

    axial_upper = 3 * one_species_upper(iv.mpf("5.5")) + one_species_upper(iv.mpf("9.5"))
    assert axial_upper < iv.mpf("0.000571")
    assert axial_upper + iv.mpf("0.0004") < iv.mpf(1) / 1024
    print("Uniform upper bound for the axial Bessel reference:", axial_upper)


def soliton_mass(d):
    h = d / 2
    xi = d / (2 - d)
    return math.exp(math.log(2 / math.sqrt(math.pi)) + gammaln(xi / 2)
                    - gammaln((1 + xi) / 2)
                    + (math.log(math.pi) + d * LOG_VERTEX
                       + gammaln(1 - h) - gammaln(h)) / (2 - d))


def axial_defect(d, time, space):
    mass = soliton_mass(d)
    xi = d / (2 - d)
    species = [mass, mass] + [2 * mass * math.sin(math.pi * j * xi / 2)
                              for j in range(1, math.ceil(1 / xi))]

    def axial_log(r, s):
        return sum(m / math.pi * (s * k1(m * r) + r * k1(m * s)) for m in species)

    return 4 * axial_log(time, space) - axial_log(2 * time, 2 * space)


def log_weight(negative_pseudoenergy):
    """Evaluate log(1+z) also when complex z has magnitude below machine epsilon."""
    z = np.exp(negative_pseudoenergy)
    small = abs(z) < 0.02
    result = np.empty_like(z)
    result[~small] = np.log1p(z[~small])
    argument = z[small]
    polynomial = 0.
    for n in reversed(range(1, 12)):
        polynomial = (-1)**(n+1) / n + argument * polynomial
    result[small] = argument * polynomial
    return result


def ring_energy(d, circumference, count=1024, limit=14., fraction=0.84):
    """Dimensionless vacuum energy Y from Eqs. (20)–(22) of arXiv:2007.06489."""
    u = soliton_mass(d) * circumference
    xi = d / (2 - d)
    contour_fraction = fraction if xi < 1 else 1 - (1 - fraction) / 8
    delta = contour_fraction * math.pi * min(1, xi) / 2
    spacing = 2 * limit / count
    rapidity = np.arange(count) * spacing - limit
    k = 2 * math.pi * np.fft.fftfreq(count, spacing)

    def kernel(shift):
        values = np.empty_like(k)
        nonzero = k != 0
        h = math.pi * abs(k[nonzero])
        numerator = -np.expm1(-abs(xi - 1) * h)
        denominator = (1 + np.exp(-h)) * -np.expm1(-xi * h)
        weight = np.exp(-min(1, xi) * h - shift * k[nonzero])
        values[nonzero] = np.sign(xi - 1) * weight * numerator / denominator
        values[~nonzero] = (xi - 1) / (2 * xi)
        return values

    real_kernel, shifted_kernel = kernel(0), kernel(2 * delta)
    shifted_sinh = np.sinh(rapidity + 1j * delta)
    driving = -1j * u * shifted_sinh
    correction = np.zeros_like(driving)
    for _ in range(100):
        weight = log_weight(-driving - correction)
        updated = np.fft.ifft(-real_kernel * np.fft.fft(weight)
                              + shifted_kernel * np.fft.fft(weight.conj()))
        error = np.max(abs(updated - correction))
        correction = updated
        if error < 1.e-15:
            break
    else:
        raise ArithmeticError("The cylinder iteration failed to converge.")
    integral = spacing * np.sum(shifted_sinh * log_weight(-driving - correction))
    return -(u / math.pi) * integral.imag


def cylinder_defect(d, **options):
    return -16 * ring_energy(d, LENGTH / 2, **options) + 4 * ring_energy(d, LENGTH, **options)


def compare_predictions():
    fine_grid = dict(count=2048, limit=20., fraction=0.9)
    u = 20.
    free = -(2 * u / math.pi) * sum((-1)**(n-1) * k1(n * u) / n for n in range(1, 12))
    assert abs(ring_energy(1., LENGTH / 2) / free - 1) < 1.e-11
    print("beta/pi, axial defect and cylinder vacuum contribution on the 4:1 rectangle")
    for d in (0.44, 0.45, 0.5, 0.75, 1., 1.25):
        cylinder = cylinder_defect(d)
        assert abs(cylinder / cylinder_defect(d, **fine_grid) - 1) < 1.e-8
        print(f"{4*d:.2f} {axial_defect(d, *SHAPES[-1]):.8g} {cylinder:.8g}")
    dimensions = np.linspace(0.5, 1.5, 1001)
    axial = np.array([[axial_defect(d, *shape) for shape in SHAPES] for d in dimensions])
    cylinder = np.array([cylinder_defect(d) for d in dimensions])
    print("Sampled axial maxima by shape:", axial.max(axis=0))
    print("Largest sampled difference on the 4:1 rectangle:", max(abs(axial[:, -1] - cylinder)))
    axial_root = brentq(lambda d: axial_defect(d, *SHAPES[-1]) - THRESHOLD, .44, .46)
    root = brentq(lambda d: cylinder_defect(d) - THRESHOLD, .44, .46)
    refined = brentq(lambda d: cylinder_defect(d, **fine_grid) - THRESHOLD, .44, .46)
    assert abs(root - refined) < 1.e-10
    print(f"Lower crossings in units of pi: axial {4*axial_root:.8f}, cylinder {4*root:.8f}")

    def breather_difference(d):
        xi = d / (2 - d)
        first_breather = 2 * soliton_mass(d) * math.sin(math.pi * xi / 2)
        return first_breather - math.log(2) / LENGTH

    beta = 4 * math.pi * brentq(breather_difference, .001, .0011, xtol=1.e-16)
    print(f"First-breather crossing of the mass bound: beta {beta:.9f}, distance {4*math.pi-beta:.8f}")


if __name__ == "__main__":
    verify_bounds()
    compare_predictions()
