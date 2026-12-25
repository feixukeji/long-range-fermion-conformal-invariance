"""Exact check of the algebraic identity behind the one-loop coefficient b_N.

Lemma 4.2 of the paper uses

    (1/4) (Delta)^2 [ S(psi1)^2 S(psi2)^2 ] at psi1 = psi2 = psi  =  b_N S(psi)^2,

with S(psi) = psi Omega psi, Delta = sum_ab Omega_ab d/dpsi2_b d/dpsi1_a
and b_N = -4 (N - 8).  The paper proves this for every even N; here it is
verified for N = 4, 6, 8, 10 by exact integer arithmetic in the Grassmann
algebra.

A monomial is stored as a bit mask (bit i stands for the i-th generator, in
increasing order) and a polynomial as a dictionary {mask: coefficient}.
"""
import sys
from collections import defaultdict
from fractions import Fraction


def mul(A, B):
    """Product in the Grassmann algebra."""
    R = defaultdict(int)
    for a, ca in A.items():
        for b, cb in B.items():
            if a & b:
                continue
            swaps, t = 0, a >> 1
            while t:
                swaps += bin(t & b).count("1")
                t >>= 1
            R[a | b] += ca * cb * (-1) ** swaps
    return {k: v for k, v in R.items() if v}


def add(A, B, factor=1):
    R = defaultdict(int, A)
    for k, v in B.items():
        R[k] += factor * v
    return {k: v for k, v in R.items() if v}


def derivative(A, i):
    """Left derivative with respect to generator i."""
    R = {}
    for a, c in A.items():
        if a >> i & 1:
            R[a ^ (1 << i)] = c * (-1) ** bin(a & ((1 << i) - 1)).count("1")
    return R


def omega(N):
    """Non-zero entries (a, b, value) of the standard symplectic matrix."""
    return ([(2 * j, 2 * j + 1, 1) for j in range(N // 2)]
            + [(2 * j + 1, 2 * j, -1) for j in range(N // 2)])


def bilinear(N, offset):
    """S(psi) for the set of generators starting at `offset`."""
    R = {}
    for a, b, s in omega(N):
        R = add(R, mul({1 << (a + offset): 1}, {1 << (b + offset): 1}), s)
    return R


def delta(A, N):
    """sum_ab Omega_ab d/dpsi2_b d/dpsi1_a ; psi1 = bits 0..N-1, psi2 = bits N..2N-1."""
    R = {}
    for a, b, s in omega(N):
        R = add(R, derivative(derivative(A, a), N + b), s)
    return R


def identify(A, N):
    """Set psi1 = psi2 = psi."""
    R = defaultdict(int)
    low = (1 << N) - 1
    for k, v in A.items():
        for kk, vv in mul({k & low: 1}, {k >> N: 1}).items():
            R[kk] += v * vv
    return {k: v for k, v in R.items() if v}


ok = True
for N in (4, 6, 8, 10):
    S1, S2 = bilinear(N, 0), bilinear(N, N)
    O1, O2 = mul(S1, S1), mul(S2, S2)
    lhs = identify(delta(delta(mul(O1, O2), N), N), N)
    expected = -4 * (N - 8)
    rhs = {k: 4 * expected * v for k, v in O1.items() if expected}
    good = lhs == rhs
    ok = ok and good
    ratios = sorted({Fraction(lhs.get(k, 0), 4 * v) for k, v in O1.items()})
    print("N = %2d   b_N = %s   expected -4(N-8) = %3d   %s"
          % (N, ", ".join(str(r) for r in ratios), expected, "OK" if good else "FAILED"))

print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
