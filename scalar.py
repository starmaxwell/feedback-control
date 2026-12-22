"""Скалярное уравнение: x' = x^3 + x^2 u.  Условия теоремы 2 и граница периода T*."""
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from gfs import Potential, Loop

x = sp.symbols('x')
pot = Potential([x**3], sp.Matrix([x**2]), (x,), order=8)
print('V =', pot.V)
assert sp.Poly(pot.V, x).coeff_monomial(x**2) == 1

for r in (.2, .05, .01):
    g = pot.gH([r])[0][0]; K = r**4 / np.sqrt(r**4 + r**6)
    d, b = g * (K * g - r**3), 2 * g * K * g
    print(f'x = {r:4.2f}: d/x^4 = {d/r**4:.5f}, d/скобка = {d/b:.5f}')
assert abs(d / r**4 - 2) < 1e-2 and abs(d / b - .25) < 1e-3

T_star = brentq(lambda T: 2 * T - 1 + np.exp(-4 * T), .2, 1)
print(f'теорема 2: T < {np.log(2)/4:.5f};  условие (4.1): T < {T_star:.5f}')

fn = lambda v: np.array([v[0]**3]); Gn = lambda v: np.array([[v[0]**2]])
for T in (.1, .17, .3, .39, .45):
    y = Loop(pot, fn, Gn, T).period([.03])[0]
    c, pred = (y - .03) / .03**3, T - (1 - np.exp(-4 * T)) / 2
    print(f'T = {T:4.2f}: (x(T)-x)/x^3 = {c:+.5f}, по формуле {pred:+.5f}')
    assert abs(c - pred) < 2e-3
print('Скалярное уравнение: проверено')
