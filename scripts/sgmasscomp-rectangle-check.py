"""Certify the aspect-ratio-two trace estimates in Section 8.

Run with Python and NumPy. Integer convolution and interval arithmetic check
the proposed trigonometric polynomials. The pressure module encloses the
Gaussian block moments for the two-size test.
"""

from collections import Counter
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from math import ceil, floor, isqrt
from pathlib import Path
from runpy import run_path

import numpy as np

square = run_path(str(Path(__file__).with_name("sgmasscomp-frequency-check.py")))
Box, PI, GAMMA, rational, shell_sum = (
    square[name] for name in ("Box", "PI", "GAMMA", "rational", "shell_sum")
)
MU = Box(33) / 8
LAMBDA = MU * MU / (4 * PI)
PHASE_SCALE = 10**11
WORK_SCALE = 10**24
DEGREE = 32
WINDOW = 70

# After the first two factors of eta(2i), the remaining product is between
# 1 - q**3/(1-q) and 1, by the product inequality on [0,1].
q_eta = (-4 * PI).exp()
eta_prefix = (-PI / 6).exp() * (1 - q_eta) * (1 - q_eta * q_eta)
ETA = eta_prefix * Box((1 - q_eta * q_eta * q_eta / (1 - q_eta)).lo, 1)


def midpoint(interval):
    return float((interval.lo + interval.hi) / 2)


def rectangle_bands(power, subdivisions, mu=MU):
    cutoff = 2**power
    half_height = isqrt(cutoff)
    half_width = isqrt((cutoff - 1) // 4)
    counts = Counter(
        max(1, 4*j*j + k*k)
        for j in range(-half_width, half_width + 1)
        for k in range(-half_height, half_height + 1) if 4*j*j + k*k < cutoff
    )
    thresholds = [
        2**j * (1 + Fraction(k, subdivisions))
        for j in range(power) for k in range(subdivisions)
    ] + [Fraction(cutoff)]
    full_diagonal = shell_sum(counts, Fraction(1), Fraction(cutoff))
    exponent = (4 * PI * ETA * ETA / mu).log() - GAMMA + (full_diagonal - 1) / PI
    bands = []
    for left, right in zip(thresholds, thresholds[1:]):
        diagonal = shell_sum(counts, left, right)
        rank_bound = diagonal / rational(1/left - 1/right)
        rank = Fraction(floor((rank_bound * 4096).lo), 4096)
        assert rank > 0
        bands.append((left, rank, 2 * diagonal / PI))
    return exponent, bands


def propose(incoming, rank, variance):
    """Use a sampled heat convolution to propose even real Fourier coefficients."""
    size = 256
    coefficients = np.zeros(size)
    for k in range(-DEGREE, DEGREE + 1):
        coefficients[k % size] = incoming[DEGREE + k] / PHASE_SCALE
    values = np.fft.ifft(coefficients).real * size
    frequencies = np.minimum(np.arange(size), size - np.arange(size))
    weights = np.exp(-midpoint(variance) * frequencies**2 / 2)
    convolved = np.fft.ifft(np.fft.fft(np.exp(values / float(rank))) * weights).real
    logarithm = float(rank) * np.log(convolved)
    modes = np.fft.fft(logarithm).real / size
    return [int(round(PHASE_SCALE * modes[abs(k)])) for k in range(-DEGREE, DEGREE + 1)]


@lru_cache(maxsize=None)
def series_order(bound):
    order, term = 0, Fraction(1)
    while True:
        if order + 2 > bound:
            tail = term * bound / (order + 1) / (1 - bound / (order + 2))
            if tail < Fraction(1, WORK_SCALE):
                return order
        order += 1
        term *= bound / order


def exponential(coefficients, offset, rank):
    """Fourier coefficients of exp((P-offset)/rank), with an l1 error in work units."""
    source = coefficients.copy()
    source[DEGREE] -= offset
    divisor = PHASE_SCALE * rank.numerator
    polynomial = [value * WORK_SCALE * rank.denominator // divisor for value in source]
    while len(polynomial) > 1 and polynomial[0] == polynomial[-1] == 0:
        polynomial = polynomial[1:-1]
    degree = (len(polynomial) - 1) // 2
    norm = sum(map(abs, polynomial))
    bound = Fraction(1, 2048)
    while bound * WORK_SCALE < norm:
        bound *= 2

    width = 2 * WINDOW + 1
    term = np.zeros(width, dtype=object)
    term[WINDOW] = WORK_SCALE
    result = term.copy()
    term_error = total_error = 0
    polynomial = np.asarray(polynomial, dtype=object)
    for order in range(1, series_order(bound) + 1):
        product = np.convolve(term, polynomial) // (order * WORK_SCALE)
        discarded = sum(map(abs, product[:degree])) + sum(map(abs, product[degree + width:]))
        propagated = ceil(Fraction(norm * term_error, order * WORK_SCALE))
        term_error = propagated + len(product) + discarded
        total_error += term_error
        term = product[degree:degree + width]
        result += term

    # One unit covers the series tail. Each of the original 65 rounded Fourier
    # coefficients costs at most one unit times exp(bound + 1).
    total_error += 1 + (2 * DEGREE + 1) * 3**ceil(bound + 1)
    return result, total_error


def heat_bounds(variance):
    """Enclose exp(-variance*k**2/2) in integer units using k**2-(k-1)**2."""
    scale = WORK_SCALE
    base = (-variance / 2).exp() * scale
    lower, upper = floor(base.lo), min(scale, ceil(base.hi))
    square_lower = lower * lower // scale
    square_upper = (upper * upper + scale - 1) // scale
    weight_lower = weight_upper = scale
    odd_lower, odd_upper = lower, upper
    bounds = [(scale, scale)]
    for _ in range(WINDOW):
        weight_lower = weight_lower * odd_lower // scale
        weight_upper = (weight_upper * odd_upper + scale - 1) // scale
        bounds.append((weight_lower, weight_upper))
        odd_lower = odd_lower * square_lower // scale
        odd_upper = (odd_upper * square_upper + scale - 1) // scale
    return bounds


def check_layer(incoming, outgoing, rank, variance):
    offset = incoming[DEGREE]
    source, source_error = exponential(incoming, offset, rank)
    target, target_error = exponential(outgoing, offset, rank)
    heat = heat_bounds(variance)
    discrepancy = 0
    for k in range(-WINDOW, WINDOW + 1):
        lower, upper = heat[abs(k)]
        coefficient = int(source[WINDOW + k])
        expected = WORK_SCALE * int(target[WINDOW + k])
        discrepancy += max(abs(lower * coefficient - expected), abs(upper * coefficient - expected))
    residual = Box(discrepancy) / WORK_SCALE**2 + Box(source_error + target_error) / WORK_SCALE
    centered = outgoing.copy()
    centered[DEGREE] -= offset
    log_norm = rational(Fraction(sum(map(abs, centered)), PHASE_SCALE) / rank)
    return rational(rank) * log_norm.exp() * residual


def theta_upper(q):
    q2 = q * q
    q4 = q2 * q2
    return 1 + 2*q + 2*q4 / (1 - q4*q)


def four_angle_bound(polynomial, d):
    """Upper bound for a unit longitudinal winding, relative to exp(mean P)."""
    coefficients, error = exponential(polynomial, polynomial[DEGREE], Fraction(4))
    radius = 12
    kept = {k: int(coefficients[WINDOW + k]) for k in range(-radius, radius + 1)}
    tail = error + sum(
        abs(int(c)) for k, c in enumerate(coefficients) if abs(k - WINDOW) > radius
    )
    norm = Box(sum(map(abs, kept.values())) + tail) / WORK_SCALE
    product_error = 4 * (Box(tail) / WORK_SCALE) * norm * norm * norm
    heat = heat_bounds(3*d/PI)
    total = 0
    for i, ci in kept.items():
        for j, cj in kept.items():
            for k, ck in kept.items():
                last = -i-j-k
                phase = (j + 2*k + 3*last) % 4
                if last not in kept or phase % 2:
                    continue
                product = ci * cj * ck * kept[last] * (1 if phase == 0 else -1)
                side = 1 if product >= 0 else 0
                total += product * heat[abs(i-k)][side] * heat[abs(j-last)][side]
    return Box(total) / WORK_SCALE**6 + product_error


def rectangle_node(d, exponent, bands, cutoff, refine_winding=False, lam=LAMBDA):
    amplitude = 2 * lam * (d * exponent).exp() / d
    shell_correction = 2 * (Box(5) / cutoff).sqrt() + Box(5) / (4 * cutoff)
    tail = amplitude * amplitude * d / (PI * cutoff * (1 - d)) * (d * shell_correction).exp()
    first = round(midpoint(amplitude) * PHASE_SCALE / 2)
    coefficients = [0] * (2 * DEGREE + 1)
    coefficients[DEGREE - 1] = coefficients[DEGREE + 1] = first
    initial_difference = amplitude - Box(2 * first) / PHASE_SCALE
    error = Box(max(abs(initial_difference.lo), abs(initial_difference.hi)))
    low_mode_polynomial = None
    for left, rank, variance_per_d in reversed(bands):
        variance = d * variance_per_d
        outgoing = propose(coefficients, rank, variance)
        error += check_layer(coefficients, outgoing, rank, variance)
        coefficients = outgoing
        if refine_winding and left == 4:
            low_mode_polynomial = coefficients

    centered_exp, exp_error = exponential(coefficients, coefficients[DEGREE], Fraction(1))
    winding = theta_upper((-PI/d).exp()) * theta_upper((-PI/(4*d)).exp()) - 1
    if refine_winding:
        assert low_mode_polynomial is not None
        relative_mean = Box(low_mode_polynomial[DEGREE] - coefficients[DEGREE]) / PHASE_SCALE
        improved = relative_mean.exp() * four_angle_bound(low_mode_polynomial, d)
        if improved.hi < 1:
            winding -= 2 * (-PI/(4*d)).exp() * (1 - improved)
    free_weight = 1 / (ETA * ETA * (4 * d).sqrt())
    haar_mean = Box(int(centered_exp[WINDOW]) + exp_error) / WORK_SCALE
    upper = (haar_mean + winding).log() + free_weight.log()
    upper += Box(coefficients[DEGREE]) / PHASE_SCALE + tail + error
    return (upper - 2*lam*(1/d - Box(".5"))).hi, error.hi


def check_cells(power, subdivisions, denominator, first, last, scales, refine_winding,
                mu=MU, pressure_gain=None):
    lam = mu*mu/(4*PI)
    exponent, bands = rectangle_bands(power, subdivisions, mu)
    nodes = {}
    for j in range(first, last + 1):
        bound, error = rectangle_node(Box(j) / denominator, exponent, bands, 2**power,
                                      refine_winding, lam)
        print(j, "node upper bound", bound, "layer error <=", error, flush=True)
        nodes[j] = bound
    worst = Decimal(0)
    cells = []
    for j in range(first, last):
        left, right = Box(j) / denominator, Box(j + 1) / denominator
        difference = 1/left.sqrt() - 1/right.sqrt()
        chord_error = 2*lam*difference*difference + (right-left)*(right-left)/(16*left*left)
        cell = Box(max(nodes[j], nodes[j + 1])) + chord_error
        if pressure_gain is not None:
            gain, _, _ = pressure_gain(j, j+1, denominator)
            cell -= 2*mu*mu*Box(gain.lo)
            cells.append((max(nodes[j], nodes[j + 1]), gain.lo, cell.hi))
            print("cell", j, "pressure gain >=", gain.lo, "excess <=", cell.hi, flush=True)
        worst = max(worst, cell.hi)
    threshold = (1 + (Box(2)/5).sqrt()).log() * (4**scales-1) / (3*4**scales)
    print("Maximum rectangle excess", worst)
    print("Strict passing threshold", threshold.lo)
    return list(nodes.values()), worst, threshold.lo, cells


def main():
    nodes, worst, threshold, _ = check_cells(17, 4, 128, 32, 48, 3, False)
    assert max(nodes) < Decimal(".153052")
    assert worst < Decimal(".153889") < Decimal(".155") < threshold
    pressure = run_path(str(Path(__file__).with_name("sgmasscomp-pressure-check.py")))
    _, worst, threshold, cells = check_cells(21, 8, 256, 96, 128, 2, True, Box(5),
                                            pressure["pressure_gain"])
    table = [
        (".198252", ".002081", ".076020"),
        (".240533", ".002505", ".094552"),
        (".290836", ".002986", ".117891"),
        (".350383", ".003534", ".146775"),
    ]
    assert len(cells) == 8*len(table)
    for row, (node_bound, gain_bound, excess_bound) in enumerate(table):
        endpoints, gains, excesses = zip(*cells[8*row:8*(row+1)])
        assert max(endpoints) < Decimal(node_bound)
        assert min(gains) > Decimal(gain_bound)
        assert max(excesses) < Decimal(excess_bound)
    assert worst < Decimal(".146775") < Decimal(".153151") < threshold


if __name__ == "__main__":
    main()
