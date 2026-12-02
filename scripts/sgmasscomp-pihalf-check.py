"""Verify the beta = pi/2 square-trace certificate using rational arithmetic."""

from collections import Counter
from fractions import Fraction as Q
from math import ceil, comb, factorial, floor


def exp_bounds(x):
    """Bounds for exp(x) from its positive Taylor series."""
    assert 0 <= x < 30
    term = total = Q(1)
    for k in range(1, 81):
        term *= x / k
        total += term
    return total, total + term * x / (81 * (1 - x / 82))


def atan_bounds(x):
    total = sum((-1)**k * x**(2*k+1) / (2*k+1) for k in range(16))
    return total, total + x**33 / 33


def constants():
    pi_lo, pi_hi = Q("3.1415926"), Q("3.1415927")
    a, b = atan_bounds(Q(1, 5))
    c, d = atan_bounds(Q(1, 239))
    assert pi_lo < 16*a - 4*d <= 16*b - 4*c < pi_hi
    log2_lo = 2 * sum(Q(1, (2*k+1)*3**(2*k+1)) for k in range(20))
    log2_hi = log2_lo + Q(3, 41*3**41)
    harmonic = sum(Q(1, k) for k in range(1, 513))
    # 1/(2(N+1)) <= H_N - log(N) - gamma <= 1/(2N).
    gamma_lo, gamma_hi = Q(".57721"), Q(".57722")
    assert gamma_lo < harmonic - 9*log2_hi - Q(1, 1024)
    assert harmonic - 9*log2_lo - Q(1, 1026) < gamma_hi

    q_lo = 1 / exp_bounds(2*pi_hi)[1]
    q_hi = 1 / exp_bounds(2*pi_lo)[0]
    eta_lo = 1 / exp_bounds(pi_hi/12)[1]
    eta_hi = 1 / exp_bounds(pi_lo/12)[0]
    for n in range(1, 4):
        eta_lo *= 1 - q_hi**n
        eta_hi *= 1 - q_lo**n
    eta_lo *= 1 - q_hi**4 / (1 - q_hi)
    assert Q(".76822") < eta_lo < eta_hi < Q(".76823")
    winding_upper = 1 + 2*q_hi**2 / (1 - q_hi**2)
    assert 2 * winding_upper**2 / Q(".76822")**2 < Q("3.389")
    assert Q("11.706")**15 < Q(15, 8)**15 * pi_lo * 5**16 * exp_bounds(gamma_lo)[0]
    return pi_lo, pi_hi, gamma_lo


def band_data(pi_lo, pi_hi, gamma_lo):
    thresholds = [1, 2, Q(21, 4), 9, 20, 35, 83, 132, 350, 1024]
    # The independent constant mode has the same variance as the first shell.
    shells = Counter(max(1, a*a + b*b) for a in range(-32, 33) for b in range(-32, 33))
    c_lo, c_hi = 1/(8*pi_hi), 1/(8*pi_lo)
    q_hi = c_hi/1024
    residual = sum(mult * (Q(1, r) - Q(1, 1024))
                   for r, mult in shells.items() if r < 1024) - 1
    exponent = 4*c_hi*residual - gamma_lo/2
    exponent = Q(ceil(exponent * 10**8), 10**8)
    amplitude = Q("18.900")
    assert 10**8 * 4*pi_hi * Q(".76823")**2 * exp_bounds(exponent)[1] < amplitude**8
    # 2*pi*sqrt(2*c*q) + pi*q/2 = sqrt(2)/128 + 1/16384.
    correction = Q("1.415")/128 + Q(1, 16384)
    assert amplitude**2 * q_hi * exp_bounds(correction)[1] / Q(7, 4) < Q(".0081")

    bands = []
    for i, (left, right) in enumerate(zip(thresholds, thresholds[1:])):
        high, low = Q(1)/left, Q(1)/right
        variance = sum(mult * (min(Q(1, r), high) - low)
                       for r, mult in shells.items() if r < right)
        rank = 5 * 2**i
        assert variance >= rank * (high - low)
        lower = floor(10**6 * c_lo * variance)
        bands.append((rank, Q(lower, 10**6)))
    return amplitude, bands


SCALE = 10**16
SIZE = 64


def product(left, right):
    """Upper bound on a cyclic convolution, in units of 1/SCALE."""
    return [(sum(left[k] * right[(j-k) % SIZE] for k in range(SIZE))
             + SCALE - 1) // SCALE for j in range(SIZE)]


def haar_bound(amplitude, bands):
    a = amplitude / bands[-1][0]
    assert a**9 / (factorial(9)*(1-a/10)) < Q(1, SCALE)
    initial = [Q(0)] * SIZE
    for n in range(9):
        for k in range(n+1):
            initial[(2*k-n) % SIZE] += (a/2)**n * comb(n, k) / factorial(n)
    coeff = [ceil(SCALE * value) + 1 for value in initial]
    for rank, variance in reversed(bands):
        for j in range(SIZE):
            u = variance * min(j, SIZE-j)**2 / 2
            lower_exp = sum(u**k / factorial(k) for k in range(17))
            coeff[j] = ceil(Q(coeff[j]) / lower_exp)
        if rank > 5:
            coeff = product(coeff, coeff)
    square = product(coeff, coeff)
    return product(product(square, square), coeff)[0]


if __name__ == "__main__":
    amplitude, bands = band_data(*constants())
    bound = haar_bound(amplitude, bands)
    assert bound == 373887114943563586619
    assert bound < 37389 * SCALE
    assert Q("3.389") * 37389 < exp_bounds(Q("11.706") + Q(".208")/4 - Q(".0081"))[0]
    assert exp_bounds(Q(".208"))[1] < Q(5, 4)
    print("Band variance lower bounds in millionths:", [int(10**6*v) for _, v in bands])
    print("Upper bound for the Haar integral:", Q(bound, SCALE))
    print("Square defect < 0.208 < log(5/4)")
