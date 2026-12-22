"""Пример 2 (неголономный интегратор): потенциал (5.2), число A(T), сходимость.

x1' = u1, x2' = u2, x3' = x2 u1 - x1 u2;  в (5.2) x.Qx = (x1 + x3)^2 + x2^2 + x3^2.
"""
import numpy as np
import sympy as sp
from gfs import Potential
from sim import make_run

X = x1, x2, x3 = sp.symbols('x1 x2 x3')
G = sp.Matrix([[1, 0], [0, 1], [x2, -x1]])
Q = [[1, 0, 1], [0, 1, 0], [1, 0, 2]]
pot = Potential([0, 0, 0], G, X, order=14, Q=Q)
S = sp.hessian(pot.V, X).subs({v: 0 for v in X})
print('8 S =', (8 * S).tolist())
assert 8 * S == sp.Matrix([[39, 0, 51], [0, 21, 0], [51, 0, 79]])

# --- 1. Ряд A(T) = kappa T^5 + O(T^6) (точная арифметика) -----------------
KEEP = [(2, 0, 0), (1, 0, 1), (0, 0, 2), (0, 2, 0), (2, 1, 0), (1, 1, 1), (0, 1, 2)]


def red(e):                         # члены p_t, влияющие на A(T)
    p = sp.Poly(sp.expand(e), *X)
    return sum(c * x1**m[0] * x2**m[1] * x3**m[2] for m, c in p.terms() if m in KEEP)


def coefs(p):                       # M11, M13, M33, M22 и коэффициенты формы N
    c = lambda m: sp.Poly(p, *X).coeff_monomial(m)
    return [2*c(x1**2), c(x1*x3), 2*c(x3**2), 2*c(x2**2), c(x1**2*x2), c(x1*x2*x3), c(x2*x3**2)]


def series(N=6):
    th, ck = sp.symbols('theta ck')
    V = red(pot.V); g = [sp.diff(V, x) for x in X]; p = [V]
    for k in range(1, N + 1):
        p.append(red(-sum(a * sp.diff(p[-1], x) for a, x in zip(g, X)) / k))
    a, b, c, d, n1, n2, n3 = [[z * (1 - th)**k for k, z in enumerate(r)] for r in zip(*map(coefs, p))]
    mul = lambda x, y: [sp.expand(sum(x[i] * y[k-i] for i in range(k+1))) for k in range(min(len(x), len(y)))]

    def per(r, f):
        H, part = [], sp.Integer(0)
        for k in range(N):
            e = sp.expand(-sum(r[k-j] * H[j] for j in range(k)) - r[0] * (part + ck) + f[k])
            s = sp.solve(sp.integrate(e, (th, 0, 1)), ck)[0]
            H.append(sp.expand(part + s)); part = sp.integrate(sp.expand(e.subs(ck, s)), th)
        return H
    h1 = per(a, [-z for z in b]); hh = mul(h1, h1)
    f = [sum(t) for t in zip(mul(b, hh), mul(c, h1), [-z for z in mul(n1, hh)], [-z for z in mul(n2, h1)], [-z for z in n3])]
    h2 = per(d, f); D = lambda h: [sp.diff(z, th) for z in h]
    return [sp.integrate(sp.expand(u - v), (th, 0, 1)) for u, v in zip(mul(h1, D(h2)), mul(h2, D(h1)))]


ser = series()
print('коэффициенты A(T) при T^0..T^5:', ser, float(ser[5]))
assert ser[:5] == [0] * 5 and ser[5] > 8

# --- 2. Полная замкнутая система ------------------------------------------
run = make_run(pot, False)


def area(T):                        # -(x3+ - x3)/x3^3 на установившейся кривой при малых x3
    v = []
    for z in (.04, .02):
        o, _ = run(np.array([0., 0., z]), T, 60, 160, -1); v.append(-(o[-1, 2] - o[-2, 2]) / o[-2, 2]**3)
    return v[1] + (v[1] - v[0]) / 3


for T in (.25, .5, 1., 2., 3., 4.): print(f'A({T}) = {area(T):.5f}')
T = 2.; A = area(T)
o, tr = run(np.array([0., 0., 1.]), T, 1000, 120, 9)
o2, _ = run(np.array([0., 0., 1.]), T, 100, 240, -1)
print('сгущение сетки:', abs(o2[100] - o[100]).max())
print('x3(jT):', {j: round(float(o[j, 2]), 4) for j in (0, 1, 10, 100, 400, 1000)}, ' (2Aj)^(-1/2) при j = 1000:', (2*A*1000)**-.5)
assert abs(A - .0110) < 1e-4 and o[1000, 2] < .25
rng = np.random.default_rng(0)
for _ in range(8):
    y = rng.uniform(-.6, .6, 3); q, _ = run(y, T, 400, 100, -1); print(np.round(y, 2), '->', np.round(q[-1], 4)); assert np.linalg.norm(q[-1]) < .3
print('Пример 2: проверено')
