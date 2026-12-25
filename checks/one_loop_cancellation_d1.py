"""Consistency check in d = 1: the first non-trivial order of conformal covariance.

At eps = 0 one has 2 Delta = 1/2, and the integral

    I(x) = int prod_{i=1}^4 |x_i - y|^{-2 Delta} dy

of the leading four-point function (Proposition 8.2) is covariant under Moebius
transformations f.  At eps != 0 the exponents add up to 2 - 4 eps instead of 2,
and the integral has an anomaly of order eps,

    G(x) = d I / d eps = int prod |x_i - y|^{-1/2} sum_i ln|x_i - y| dy .

The second order term of the flow contributes, in the channel (12)(34), the
renormalized bubble

    B(x) = int dy A12(y) int dz [ A34(z) - A34(y) 1_{|z-y|<1} ] / |z - y| ,
    A12(y) = |x1 - y|^{-1/2} |x2 - y|^{-1/2}  (and A34 likewise).

At the fixed point coupling of Theorem 4.3 the two anomalies must cancel.  With
D = G - B and W = prod_i |f'(x_i)|^{-1/4} this is the statement

    D(f(x)) = W [ D(x) + (1/2) sum_i ln|f'(x_i)| I(x) ] .

The program checks it for three maps f(x) = x / (1 - t x), and also prints the
ratio obtained from G alone, which is far from 1.
"""
import sys

import numpy as np


def nodes(a, b, n=70, T=3.4):
    """Tanh-sinh quadrature on (a, b); integrable end point singularities are allowed."""
    t = np.linspace(-T, T, n)
    h = t[1] - t[0]
    s = np.pi / 2 * np.sinh(t)
    p = 1 / (1 + np.exp(-2 * s))
    w = (b - a) * h * np.pi / 2 * np.cosh(t) / (2 * np.cosh(s) ** 2)
    return a + (b - a) * p, w


def pieces(points):
    """Quadrature on the whole line, split at the given singular points."""
    points = sorted(points)
    out = [nodes(a, b) for a, b in zip(points[:-1], points[1:])]
    L = max(1, points[-1] - points[0])
    for end, sign in ((points[-1], 1), (points[0], -1)):
        v, w = nodes(0, 1)               # half line: y = end + sign * L * v / (1 - v)
        q = v[::-1]                      # q = 1 - v by symmetry of the nodes
        out.append((end + sign * L * v / q, w * L / q ** 2))
    return (np.concatenate([o[0] for o in out]),
            np.concatenate([o[1] for o in out]))


def A(y, points):
    return np.prod([np.abs(y - q) ** -0.5 for q in points], axis=0)


def compute(X):
    """Return I, G and B for the four points X."""
    y, w = pieces(X)
    keep = np.all([np.abs(y - q) > 1e-13 for q in X], axis=0) & np.isfinite(w)
    y, w = y[keep], w[keep]
    a = A(y, X)
    I = (w * a).sum()
    G = (w * a * sum(np.log(np.abs(y - q)) for q in X)).sum()

    B = 0.0
    P = X[2:]
    for yy, ww in zip(y, w):
        d = min(abs(yy - q) for q in P) / 2
        c = A(np.array([yy]), P)[0]
        # |z - y| >= d
        z, v = pieces(list(P) + [yy - d, yy + d])
        far = ((np.abs(z - yy) >= d * (1 - 1e-12))
               & np.all([np.abs(z - q) > 1e-14 for q in P], axis=0))
        s = (v[far] * A(z[far], P) / np.abs(z[far] - yy)).sum()
        # |z - y| < d, with the subtraction done on symmetric pairs
        t, vt = nodes(0, d, 40)
        s += (vt * (A(yy + t, P) + A(yy - t, P) - 2 * c) / t).sum()
        # the part d < |z - y| < 1 of the subtracted term
        s += 2 * c * np.log(d)
        B += ww * A(np.array([yy]), X[:2])[0] * s
    return I, G, B


X = np.array([-1.0, 0.35, 1.3, 2.6])
I0, G0, B0 = compute(X)
ok = True
for t in (0.12, -0.2, 0.25):
    fX = X / (1 - t * X)
    derivative = (1 - t * X) ** -2.0
    W = np.prod(derivative ** -0.25)
    I1, G1, B1 = compute(fX)
    shift = 0.5 * np.log(derivative).sum() * I0
    ratio_I = I1 / (W * I0)
    ratio_D = (G1 - B1) / (W * (G0 - B0 + shift))
    ratio_G = G1 / (W * (G0 + shift))
    good = abs(ratio_I - 1) < 1e-5 and abs(ratio_D - 1) < 1e-5
    ok = ok and good
    print("t = %5.2f   I: ratio %.6f   D = G - B: ratio %.6f   (G alone: %.4f)   %s"
          % (t, ratio_I, ratio_D, ratio_G, "OK" if good else "FAILED"))

print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
