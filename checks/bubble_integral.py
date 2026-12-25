"""Numerical check of the integral in Lemma 4.2 of the paper at eps = 0:

    integral over R^d of ( P_{1/g,inf}^2 - P_{1,inf}^2 )  =  c_u^2 |S^{d-1}| ln g ,

where P_{s,inf}(x) = int_s^inf t^{2 Delta - 1} u(t x) dt, 2 Delta = d/2, and
c_u is defined by P_{0,inf}(x) = c_u |x|^{-2 Delta}.

The test cutoff is given by  u^(q) = |q|^2 exp(-|q|^2), that is,
u(x) = (4 pi)^{-d/2} exp(-|x|^2/4) (d/2 - |x|^2/4).

For this cutoff the moments of u are incomplete gamma functions: with s = t^2/4,

    int t^{d/2 - 1} u(t) dt
        = 2^{d/2 - 1} (4 pi)^{-d/2} [ (d/4) lower_gamma(d/4, s) + s^{d/4} exp(-s) ],

so P_{s,inf} is evaluated in closed form and only the outer integral is numerical.
"""
import sys
from math import exp, log, pi

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, gammainc


def u(r, d):
    return (4 * pi) ** (-d / 2) * np.exp(-r * r / 4) * (d / 2 - r * r / 4)


ok = True
g = 5.0
for d in (1, 2, 3):
    sphere = 2 * pi ** (d / 2) / gamma(d / 2)          # area of S^{d-1}
    a = d / 2                                          # a = 2 Delta at eps = 0
    c_u = quad(lambda t: t ** (a - 1) * u(t, d), 0, 60, limit=400)[0]

    def primitive(t):
        """A primitive of t^{a-1} u(t)."""
        s = t * t / 4
        lower = gamma(d / 4) * gammainc(d / 4, s)
        return (2 ** (d / 2 - 1) * (4 * pi) ** (-d / 2)
                * (d / 4 * lower + s ** (d / 4) * exp(-s)))

    def moment(lo, hi):
        """int_lo^hi t^{a-1} u(t) dt."""
        return primitive(hi) - primitive(lo)

    def integrand(q):                                  # radial variable r = e^q
        r = exp(q)
        # P_{s,inf}(r) = r^{-a} int_{s r}^inf t^{a-1} u(t) dt.  The difference of
        # squares is written as a product to avoid cancellation at small r.
        inner = moment(r / g, r)                       # r^a P_{1/g,1}
        outer = moment(r, max(60, r + 1))              # r^a P_{1,inf}
        return inner * (inner + 2 * outer) * exp((d - 2 * a) * q)

    value = sphere * sum(quad(integrand, lo, hi, limit=200, epsabs=1e-13)[0]
                         for lo, hi in ((-40, -5), (-5, 0), (0, 3), (3, 6)))
    formula = c_u * c_u * sphere * log(g)
    error = abs(value - formula) / abs(formula)
    mean = sphere * quad(lambda r: u(r, d) * r ** (d - 1), 0, 60)[0]
    good = error < 1e-5 and abs(mean) < 1e-8
    ok = ok and good
    print("d = %d   c_u = %.6f   integral = %.8f   formula = %.8f   "
          "relative error = %.1e   |int u| < 1e-8: %s   %s"
          % (d, c_u, value, formula, error, abs(mean) < 1e-8,
             "OK" if good else "FAILED"))

print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
