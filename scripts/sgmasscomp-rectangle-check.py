"""Verify the rectangular trace bound by checking trigonometric polynomials."""
from collections import Counter
from pathlib import Path
from decimal import Decimal as D
from fractions import Fraction as Q
from math import ceil, floor, isqrt
from runpy import run_path
from functools import lru_cache

import numpy as np

square = run_path(str(Path(__file__).with_name("sgmasscomp-frequency-check.py")))
Box, PI, GAMMA, rational, shell_sum = (square[key] for key in
                                       ("Box", "PI", "GAMMA", "rational", "shell_sum"))
CUTOFF = 131072
MU = Box(33)/8
LAM = MU*MU/(4*PI)
PHASE_SCALE = 10**11
WORK_SCALE = 10**24
DEGREE = 32
WINDOW = 70
# The product formula for eta(2i), bounded after its first two factors.
qeta = (-4*PI).exp()
eta_prefix = (-PI/6).exp()*(1-qeta)*(1-qeta*qeta)
ETA = eta_prefix*Box((1-qeta*qeta*qeta/(1-qeta)).lo,1)


def midpoint(a):
    return float((a.lo+a.hi)/2)


def rectangle_bands():
    radius = isqrt(CUTOFF)
    half_width = isqrt((CUTOFF-1)//4)
    counts = Counter(max(1,4*j*j+k*k) for j in range(-half_width,half_width+1)
                     for k in range(-radius,radius+1) if 4*j*j+k*k < CUTOFF)
    thresholds = [Q(2**j)*(1+Q(h,4)) for j in range(17) for h in range(4)]
    thresholds.append(Q(CUTOFF))
    f = (4*PI*ETA*ETA/MU).log()-GAMMA+(shell_sum(counts,Q(1),Q(CUTOFF))-1)/PI
    bands = []
    for left,right in zip(thresholds,thresholds[1:]):
        diagonal = shell_sum(counts,left,right)
        ratio = diagonal/rational(1/left-1/right)
        # A lower dyadic bound on the admissible rank, strictly positive.
        rank_num = floor((ratio*4096).lo)
        assert rank_num > 0
        bands.append((Q(rank_num,4096), 2*diagonal/PI))
    return f,bands


def propose(c_in, rank, variance):
    # Floating point only proposes a witness; verification accepts any coefficients.
    size = 256
    co = np.zeros(size)
    for k in range(-DEGREE,DEGREE+1):
        co[k % size] = c_in[DEGREE+k]/PHASE_SCALE
    values = np.fft.ifft(co).real*size
    n = float(rank)
    freqs = np.minimum(np.arange(size),size-np.arange(size))
    weights = np.exp(-midpoint(variance)*freqs*freqs/2)
    image = n*np.log(np.fft.ifft(np.fft.fft(np.exp(values/n))*weights).real)
    output = np.fft.fft(image).real/size
    return [int(round(PHASE_SCALE*output[abs(k)])) for k in range(-DEGREE,DEGREE+1)]


@lru_cache(maxsize=None)
def series_order(bound):
    # bound exceeds the coefficient norm and is a positive dyadic rational.
    n, term = 0, Q(1)
    while n+2 <= bound or term*bound/(n+1)/(1-bound/(n+2)) >= Q(1,WORK_SCALE):
        n += 1
        term *= bound/n
    return n


def exponential(c, offset, rank):
    """Polynomial approximant of exp((P-offset)/rank), plus its Fourier l1 error."""
    numer, denom = rank.numerator, rank.denominator
    src = c.copy()
    src[DEGREE] -= offset
    scale = PHASE_SCALE * numer
    poly = [v*WORK_SCALE*denom//scale for v in src]
    # Remove matching outer zeros before multiplying the Fourier polynomials.
    while len(poly)>1 and poly[0] == poly[-1] == 0:
        poly=poly[1:-1]
    m=(len(poly)-1)//2
    norm = sum(map(abs,poly))
    bound=Q(1,2048)
    while bound*WORK_SCALE < norm:
        bound *= 2
    K = WINDOW
    width = 2*K+1
    term = np.zeros(width, dtype=object)
    term[K] = WORK_SCALE
    coeff = term.copy()
    err = 0
    total_err = 0
    poly=np.asarray(poly,dtype=object)
    for j in range(1,series_order(bound)+1):
        full = np.convolve(term,poly)//(j*WORK_SCALE)
        discarded = sum(abs(v) for v in full[:m])+sum(abs(v) for v in full[m+width:])
        err = ceil(Q(norm*err,j*WORK_SCALE)) + len(full) + discarded
        total_err += err
        term = full[m:m+width]
        coeff += term
    # The input fixed-point error is at most (2*DEGREE+1)/WORK_SCALE.
    # exp(bound+1) < 3**ceil(bound+1), also for a negative constant term.
    total_err += 1+(2*DEGREE+1)*3**ceil(bound+1)
    return coeff,total_err


def heat_bounds(v):
    scale=WORK_SCALE
    t=(-v/2).exp()*scale
    lo, hi=floor(t.lo), min(scale,ceil(t.hi))
    low2, high2=lo*lo//scale,(hi*hi+scale-1)//scale
    lpow=hpow=scale
    lodd,hodd=lo,hi
    pairs=[(scale,scale)]
    for j in range(1,WINDOW+1):
        lpow=lpow*lodd//scale
        hpow=(hpow*hodd+scale-1)//scale
        pairs.append((lpow,hpow))
        lodd=lodd*low2//scale
        hodd=(hodd*high2+scale-1)//scale
    return pairs


def check_layer(c_in,c_out,rank,v):
    offset=c_in[DEGREE]
    x,ex=exponential(c_in,offset,rank)
    y,ey=exponential(c_out,offset,rank)
    factors=heat_bounds(v)
    diff=0
    for j in range(-WINDOW,WINDOW+1):
        lo,hi=factors[abs(j)]
        a=int(x[WINDOW+j])
        b=WORK_SCALE*int(y[WINDOW+j])
        diff+=max(abs(lo*a-b),abs(hi*a-b))
    residual=Box(diff)/(WORK_SCALE**2)+Box(ex+ey)/WORK_SCALE
    # exp((P_out-offset)/rank) is at least exp(-oscillation).
    oscillation = rational(Q(sum(abs(v) for v in c_out)-abs(c_out[DEGREE])
                             +abs(c_out[DEGREE]-offset),PHASE_SCALE)/rank)
    return rational(rank)*oscillation.exp()*residual


def rectangle_node(d,f,bands):
    K=CUTOFF
    A=2*LAM*(d*f).exp()/d
    tail=A*A*d/(PI*K*(1-d))*(d*(2*(Box(5)/K).sqrt()+Box(5)/(4*K))).exp()
    first=round(midpoint(A)*PHASE_SCALE/2)
    c=[0]*(2*DEGREE+1)
    c[DEGREE-1] = c[DEGREE+1] = first
    diff = A-Box(2*first)/PHASE_SCALE
    error=Box(max(abs(diff.lo),abs(diff.hi)))
    for rank,v in reversed(bands):
        out=propose(c,rank,d*v)
        error+=check_layer(c,out,rank,d*v)
        c=out
    h,eh=exponential(c,c[DEGREE],Q(1))
    # Nonzero winding gives exactly the exponential of the constant coefficient.
    q1=(-PI/d).exp()
    q2=(-PI/(4*d)).exp()
    def theta_upper(q):
        return 1+2*q+2*q*q*q*q/(1-q*q*q*q*q)

    winding=theta_upper(q1)*theta_upper(q2)-1
    G0=1/(ETA*ETA*(4*d).sqrt())
    upper=(Box(int(h[WINDOW])+eh)/WORK_SCALE + winding).log()
    upper+= G0.log()+Box(c[DEGREE])/PHASE_SCALE+tail+error
    return (upper-2*LAM*(1/d-Box(".5"))).hi,error.hi


def main():
    f,bands=rectangle_bands()
    nodes=[]
    for j in range(32,49):
        hi,err=rectangle_node(Box(j)/128,f,bands)
        print(j,round(hi,8),'residual',round(err,8),flush=True)
        nodes.append(hi)
    worst=D(0)
    for j in range(32,48):
        a,b=Box(j)/128,Box(j+1)/128
        delta=1/a.sqrt()-1/b.sqrt()
        chord=2*LAM*delta*delta+(b-a)*(b-a)/(16*a*a)
        worst=max(worst,(Box(max(nodes[j-32:j-30]))+chord).hi)
    print("Maximum rectangle excess",worst)
    assert worst<D(".155")
    lim=(1+(Box(2)/5).sqrt()).log()*21/64
    print("Strict passing threshold",lim.lo)
    assert lim.lo>D(".155")


if __name__=="__main__":
    main()
