"""Enclose the unit-square excess for 0 < beta/(4*pi) <= 1/4 (Section 8)."""

from collections import Counter
from decimal import Decimal as D, ROUND_CEILING, getcontext
from fractions import Fraction as Q
from math import ceil, comb, factorial, floor, isqrt

getcontext().prec = 50


class Box:
    """Closed decimal intervals. Each rounded real operation is enlarged by one ulp."""

    def __init__(self, lo, hi=None):
        self.lo = D(lo)
        self.hi = D(hi) if hi is not None else self.lo

    def __add__(self, other):
        other = box(other)
        return Box((self.lo + other.lo).next_minus(), (self.hi + other.hi).next_plus())

    __radd__ = __add__

    def __neg__(self):
        return Box(self.hi.copy_negate(), self.lo.copy_negate())

    def __sub__(self, other):
        return self + (-box(other))

    def __rsub__(self, other):
        return box(other) + (-self)

    def __mul__(self, other):
        other = box(other)
        products = [a*b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Box(min(products).next_minus(), max(products).next_plus())

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = box(other)
        assert other.lo > 0
        return self * Box((1/other.hi).next_minus(), (1/other.lo).next_plus())

    def __rtruediv__(self, other):
        return box(other) / self

    def exp(self):
        return Box(self.lo.exp().next_minus(), self.hi.exp().next_plus())

    def log(self):
        assert self.lo > 0
        return Box(self.lo.ln().next_minus(), self.hi.ln().next_plus())

    def sqrt(self):
        assert self.lo >= 0
        return Box(self.lo.sqrt().next_minus(), self.hi.sqrt().next_plus())


def box(x):
    return x if isinstance(x, Box) else Box(x)


def rational(q):
    return Box(q.numerator) / q.denominator


# Rational enclosures established by sgmasscomp-pihalf-check.py (Section 8).
PI = Box("3.1415926", "3.1415927")
GAMMA = Box(".57721", ".57722")
ETA = Box(".76822", ".76823")
MU = Box("4.5")
LAM = MU*MU/(4*PI)


def shells(limit):
    bound = isqrt(limit)
    return Counter(max(1, j*j+k*k) for j in range(-bound, bound+1)
                   for k in range(-bound, bound+1) if j*j+k*k < limit)


def shell_sum(counts, left, right):
    """Enclose the rational sum using a grid of 2**(-50) per distinct radius."""
    scale = 2**50
    upper, lower = 0, 0
    for radius, multiplicity in counts.items():
        if radius >= right:
            continue
        term = multiplicity * (1/max(Q(radius), left) - 1/right) * scale
        upper += ceil(term)
        lower += floor(term)
    return Box(lower, upper) / scale


def exponent(sums):
    return (4*PI*ETA*ETA/MU).log() - GAMMA + (sums-1)/(2*PI)


def small_cells():
    limit = 32
    counts = shells(limit)
    radii = sorted(counts)
    f = exponent(shell_sum(counts, Q(1), Q(limit)))
    assert f.lo > 0
    layers = []
    rank = 0
    for left, right in zip(radii, radii[1:] + [limit]):
        rank += counts[left]
        k = rational(Q(rank, 2)*(Q(1, left)-Q(1, right)))/PI
        layers.append((rank, k))

    worst = D(0)
    for j in range(64):
        lo, hi = Box(j)/2048, Box(j+1)/2048
        u_lo = LAM*(lo*f).exp()
        u_hi = LAM*(hi*f).exp()
        h = (hi*((Box(2)/limit).sqrt()+Box(1)/(4*limit))).exp()
        j_upper = u_hi*h/(PI*limit*(1-hi/2))
        cost = u_hi*u_hi*h*h*(1+1/Box(2*limit).sqrt())*(1+1/Box(2*limit).sqrt())
        cost = cost/(2*PI*limit*(1-hi/2)*(1-hi))
        excess = LAM*(((hi*f).exp()-1)/hi+Box(".5"))+cost
        u = u_lo/(1+j_upper)
        for n, k in reversed(layers):
            decay = (-k*hi).exp()
            # (1-exp(-kd))/d decreases with d.
            t = (2*u/n)*(1-decay)/hi
            excess -= (Box(n)/2)*(1+t).log()
            # Inverse of the outgoing scaled amplitude increases with d.
            u = 1/((k*hi).exp()/u + (Box(2)/n)*((k*hi).exp()-1)/hi)
        assert (u/hi).lo > 16
        haar = (1+hi/(4*u)+Box(".0001"))/(2*ETA*ETA*(PI*u).sqrt())
        worst = max(worst, (excess+haar.log()).hi)
    return worst


SCALE = 10**22
SIZE = 64
LEVELS = [Q(t) for t in (1, 2, "5.25", 9, 20, 35, 83, 132, 350,
                           1024, 2048, 4096, 8192, 16384, 32768, 65536)]


def fourier_data():
    counts = shells(65536)
    bands = []
    for i, (left, right) in enumerate(zip(LEVELS, LEVELS[1:])):
        n = 5 * 2**i
        variance = shell_sum(counts, left, right)
        if sum(mult for r, mult in counts.items() if r <= left) < n:
            assert variance.lo > rational(n*(1/left-1/right)).hi
        bands.append((n, variance/PI))
    return exponent(shell_sum(counts, LEVELS[0], LEVELS[-1])), bands


def convolution(a, b):
    """Upper bound for grouped, nonnegative coefficients in units of 1/SCALE."""
    return [(sum(a[k]*b[(j-k) % SIZE] for k in range(SIZE))+SCALE-1)//SCALE
            for j in range(SIZE)]


def scaled_upper(x):
    return int((x*SCALE).hi.to_integral_value(rounding=ROUND_CEILING))


def fourier_node(d, f, bands):
    limit = int(LEVELS[-1])
    amplitude = LAM*(d*f).exp()/d
    tail = amplitude*amplitude*d/(2*PI*limit*(1-d))
    tail *= (d*(2*(Box(2)/limit).sqrt()+Box(1)/(2*limit))).exp()
    a = Q(amplitude.hi)/bands[-1][0]
    assert 0 < a < 1
    assert a**9/(factorial(9)*(1-a/10)) < Q(1, SCALE)
    poly = [Q(0)]*SIZE
    for n in range(9):
        for k in range(n+1):
            poly[(2*k-n) % SIZE] += (a/2)**n*comb(n,k)/factorial(n)
    coeff = [1+ceil(SCALE*p) for p in poly]
    for n, v in reversed(bands):
        # If t >= exp(-v d/2), the upper factors t**(j*j) follow by
        # successive odd powers t**(2*j+1). All products round upwards.
        t = min(SCALE, scaled_upper((-v*d/2).exp()))
        t2 = (t*t+SCALE-1)//SCALE
        power, odd = SCALE, t
        for j in range(1, SIZE//2+1):
            power = (power*odd+SCALE-1)//SCALE
            coeff[j] = (coeff[j]*power+SCALE-1)//SCALE
            if SIZE-j != j:
                coeff[SIZE-j] = (coeff[SIZE-j]*power+SCALE-1)//SCALE
            odd = (odd*t2+SCALE-1)//SCALE
        if n > 5:
            coeff = convolution(coeff, coeff)
    square = convolution(coeff, coeff)
    haar = Box(convolution(convolution(square, square), coeff)[0])/SCALE
    root = Box(coeff[0])/SCALE
    winding = Box(".0075")*root*root*root*root*root
    gross = tail+((haar+winding)/(ETA*ETA*(2*d).sqrt())).log()
    return (gross-LAM*(1/d-Box(".5"))).hi


def main():
    q = (-2*PI).exp()
    assert (4*q/((1-q)*(1-q))).hi < D(".0075")
    assert ((32*PI).sqrt()*Box(-16).exp()).hi < D(".0001")
    low = small_cells()
    print("0 < d <= 1/32, upper bound on the excess", low)
    assert low < D(".05610")
    f, bands = fourier_data()
    nodes = [fourier_node(Box(j)/1024, f, bands) for j in range(32,257)]
    worst = D(0)
    for j, (left, right) in enumerate(zip(nodes, nodes[1:]), 32):
        a, b = Box(j)/1024, Box(j+1)/1024
        difference = 1/a.sqrt()-1/b.sqrt()
        chord = LAM*difference*difference
        worst = max(worst, (Box(max(left,right))+chord).hi)
    print("1/32 <= d <= 1/4, upper bound on the excess", worst)
    assert worst < D(".07070")
    assert ((Box(5)/4).log()*63/192).lo > D(".072")
    print("A square of side 1, 2, or 4 passes for every 0 < beta <= pi.")


if __name__ == "__main__":
    main()
