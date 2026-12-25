"""Symbolic check of two identities for the special conformal fields

    xi_b(x) = 2 (b.x) x - |x|^2 b,     sigma_b(x) = div xi_b / d = 2 b.x ,

in dimensions d = 1, 2, 3.

(1) Used in Lemma 5.1:
      (xi_b(x) - xi_b(y)).(x - y) = (1/2)(sigma_b(x) + sigma_b(y)) |x - y|^2 .
(2) Used in the proof of Theorem 5.3:
      xi_b(x + c) = xi_b(x) + 2 (b.c) x + 2 [(b.x) c - (c.x) b] + xi_b(c),
    that is, a translate of xi_b is xi_b plus a dilation, a rotation and a
    translation.
"""
import sys

import sympy as sp

ok = True
for d in (1, 2, 3):
    x = sp.Matrix(sp.symbols("x1:%d" % (d + 1)))
    y = sp.Matrix(sp.symbols("y1:%d" % (d + 1)))
    b = sp.Matrix(sp.symbols("b1:%d" % (d + 1)))
    c = sp.Matrix(sp.symbols("c1:%d" % (d + 1)))

    def xi(v):
        return 2 * b.dot(v) * v - v.dot(v) * b

    pairing = sp.expand((xi(x) - xi(y)).dot(x - y)
                        - (b.dot(x) + b.dot(y)) * (x - y).dot(x - y))
    divergence = sp.expand(sum(sp.diff(xi(x)[i], x[i]) for i in range(d))
                           - 2 * d * b.dot(x))
    translate = sp.expand(xi(x + c) - xi(x) - 2 * b.dot(c) * x
                          - 2 * (b.dot(x) * c - c.dot(x) * b) - xi(c))
    results = (pairing == 0, divergence == 0, translate == sp.zeros(d, 1))
    ok = ok and all(results)
    print("d = %d   identity (1): %s   div xi_b = d sigma_b: %s   identity (2): %s"
          % ((d,) + results))

print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
