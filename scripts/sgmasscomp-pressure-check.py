"""Certify the Gaussian block pressure correction in Section 8.

Scalar functions use outward decimal intervals. All triangle bounds and
radial weights are evaluated and summed with exact integers.
"""

from fractions import Fraction
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

square = run_path(str(Path(__file__).with_name("sgmasscomp-frequency-check.py")))
Box, PI = square["Box"], square["PI"]
BLOCK = 4
MIN_POWER = -22
MAX_RADIUS = 6
MOMENT_SCALE = 2**80


class WickValues(NamedTuple):
    """The five increasing functions in the moment formulas and their argument."""

    x: object
    A: object
    D: object
    H: object
    k: object
    I: object


def euler_gamma():
    """Consecutive Euler--Maclaurin bounds at n=64."""
    n = 64
    harmonic = sum((Box(1) / j for j in range(1, n + 1)), Box(0))
    lower = harmonic - Box(n).log() - Box(1)/(2*n) + Box(1)/(12*n*n) - Box(1)/(120*n**4)
    return Box(lower.lo, (lower + Box(1)/(252*n**6)).hi)


GAMMA = euler_gamma()


@lru_cache(maxsize=None)
def bessel(radius):
    """Enclose K_0(r) for a positive dyadic r <= 6."""
    r = Box(radius.numerator)/radius.denominator
    t = r*r/4
    term = total = Box(1)
    harmonic = weighted = Box(0)
    for j in range(1, 41):
        harmonic += Box(1)/j
        term = term*t/(j*j)
        total += term
        weighted += term*harmonic
    first_tail = term*t/41**2
    total += Box(0, (2*first_tail).hi)
    weighted += Box(0, (84*first_tail).hi)
    value = weighted - ((r/2).log()+GAMMA)*total
    assert value.lo > 0
    return value


def radial_grid(subdivisions):
    """Grid endpoints as integer numerators over a common denominator."""
    unit = subdivisions * 2**(-MIN_POWER)
    edges = [(subdivisions+k) * 2**(power-MIN_POWER)
             for power in range(MIN_POWER, 3) for k in range(subdivisions)]
    end = MAX_RADIUS*unit
    return unit, [r for r in edges if r < end] + [end]


def hyperbolics_at(value):
    x = Box(value)
    pos, neg = x.exp(), (-x).exp()
    a = (pos+neg)/2-1
    d = (pos-neg)/2-x
    h = a-x*x/2
    k = x-1+neg
    return WickValues(x, a, d, h, k, 1-neg)


def hyperbolics(x):
    # All six functions increase on the positive axis. Evaluating each end
    # separately preserves the small positive fourth-order remainder.
    lower, upper = hyperbolics_at(x.lo), hyperbolics_at(x.hi)
    return WickValues(*(Box(lo.lo, hi.hi) for lo, hi in zip(lower, upper)))


def scaled_endpoint(box, upper):
    """An outward integer endpoint in units of 1/MOMENT_SCALE."""
    if upper:
        return ceil(Fraction(box.hi)*MOMENT_SCALE)
    return floor(Fraction(box.lo)*MOMENT_SCALE)


def moment_tables(edges, unit, left, right):
    low, high, exp_lower = [], [], []
    for r, s in zip(edges, edges[1:]):
        lo = 2*left*bessel(Fraction(s, unit))
        hi = 2*right*bessel(Fraction(r, unit))
        low.append(WickValues(*(scaled_endpoint(v, False) for v in hyperbolics(lo))))
        high.append(WickValues(*(scaled_endpoint(v, True) for v in hyperbolics(hi))))
        exp_lower.append(scaled_endpoint((-hi).exp(), False))
    assert min(min(row) for row in low) >= 0 and min(exp_lower) >= 0
    return low, high, exp_lower


def variance_half(left):
    """Lower bound on E[W_B^2]/(2|B|), increasing with frequency."""
    unit, edges = radial_grid(128)
    total = Box(0)
    for a, b in zip(edges, edges[1:]):
        overlap = 1-4*Box(b)/(unit*PI*BLOCK)
        if overlap.lo <= 0:
            break
        x = 2*left*bessel(Fraction(b, unit))
        # H(x) has a positive Taylor series beginning at order four.
        h = hyperbolics(x).H
        weight = Box(b*b-a*a)/(2*unit**2)
        total += weight*overlap*h
    return PI*total/((4*PI*left)*(4*PI*left))


def triangle_negative(a, b, c, a_hi, b_hi, c_hi, exp_minus_a):
    """Upper bound on max(0,-T) in units of 1/(4*MOMENT_SCALE**4).

    The three arguments without a suffix are lower endpoints. Scale each
    monomial by the common denominator before any addition or subtraction.
    """
    q = MOMENT_SCALE
    pairs = 4*q**2*(a.H*(b.H+c.H)+b.H*c.H)
    odd = (a_hi.D*b_hi.D*c_hi.D + a_hi.x*b_hi.D*c_hi.D
           + b_hi.x*a_hi.D*c_hi.D + c_hi.x*a_hi.D*b_hi.D)
    raw = 4*q*(odd-a.A*b.A*c.A)-pairs
    grouped = 4*q*(
        a_hi.I*b_hi.D*c_hi.D+b_hi.I*a_hi.D*c_hi.D+c_hi.I*a_hi.D*b_hi.D
        - a.k*b.k*c.D-b.k*c.k*a.D-c.k*a.k*b.D-a.k*b.k*c.k
    )-pairs
    if min(raw, grouped) <= 0:
        return 0

    # H(b+c) is in units of 1/q**2.
    h_sum = q*(b.H+c.H)+b.A*c.A+b.D*c.D+b.x*c.D+c.x*b.D
    positive = 2*q*exp_minus_a*h_sum + 4*q*a.x*(c.x*b.D+b.x*c.D) + b.x**2*c.x**2
    negative = ((4*q**3+2*q*a_hi.x**2)*(b_hi.H+c_hi.H)
                + 2*q*(c_hi.x**2*b_hi.A+b_hi.x**2*c_hi.A))
    return max(0, min(raw, grouped, negative-positive))


def cubic_negative_sixth(left, right):
    """Bound -E[W_B^3]/(6|B|) over one closed interval in d."""
    subdivisions = 16
    unit, edges = radial_grid(subdivisions)
    low, high, exp_lower = moment_tables(edges, unit, left, right)
    weights = [s*s-r*r for r, s in zip(edges, edges[1:])]
    total = 0
    for i, a in enumerate(low):
        for j in range(i, len(weights)):
            largest_side = edges[i+1]+edges[j+1]
            worst = 0
            # s <= t <= r+s <= 2s. Doubling a bin advances one octave.
            for k in range(j, min(j+subdivisions+1, len(weights))):
                if edges[k] > largest_side:
                    break
                bound = triangle_negative(a, low[j], low[k], high[i], high[j],
                                          high[k], exp_lower[i])
                worst = max(worst, bound)
            total += weights[i]*weights[j]*worst
    # Each radial weight has denominator 2*unit**2.
    radial = Box(total)/(16*MOMENT_SCALE**4*unit**4) + Box(72)/2**(-MIN_POWER)
    beta = 4*PI*left
    return 4*PI*PI*radial/(beta*beta*beta)


def pressure_gain(first, last, denominator):
    """Dimensionless lower correction to p_G on one closed frequency cell."""
    left, right = Box(first)/denominator, Box(last)/denominator
    second = variance_half(left)
    third_loss = cubic_negative_sixth(left, right)
    gain = (1 + BLOCK**2*(second-third_loss)).log()/BLOCK**2
    assert gain.lo > 0
    return gain, second, third_loss


if __name__ == "__main__":
    for j in range(96, 128):
        gain, variance, loss = pressure_gain(j, j+1, 256)
        print(j, "gain >=", gain.lo, "half variance density >=", variance.lo,
              "cubic loss <=", loss.hi, flush=True)
