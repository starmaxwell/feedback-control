"""Теорема 4 (условие Брокетта): коэффициенты V, число A и разложения (6.4)."""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from gfs import Potential, Loop

a, b, k = (1, 2), (1, 1), (2, 3)
T = 1.0
x1, x2, z = sp.symbols('x1 x2 z')


def data(c):
    d1, d2 = -a[0] * x1 + b[0] * z**2, -a[1] * x2 + b[1] * z**3
    f = [d1, d2, z**2 * (x2 * d1 - x1 * d2) + c * z**8]
    G = sp.Matrix([[1, 0], [0, 1], [z**2 * x2, -z**2 * x1]])
    return f, G


# --- 1. Формулы для Q_i, B_{2,i} и независимое вычисление V -------------
def QB(i):
    A, B, K = map(sp.Integer, (a[i], b[i], k[i]))
    q0 = 1 + A**2; B0 = -2 * A * B / (K + 1)
    q1 = q0 + (q0 - A)**2 / 2; B1 = B0 + (q0 - A) * (B + B0) / (K + 1)
    return q1 + (q1 - A)**2 / 2, B1 + ((q1 - A) * (B + B1) + 2 * K * B1) / (K + 1)


coef = [QB(0), QB(1)]
print('Q1, B21, Q2, B22 =', *coef[0], *coef[1])
f, G = data(sp.Integer(1))
pot = Potential(f, G, (x1, x2, z), order=12, weights=[2, 3, 1])
g = pot.grad(pot.V)
for i, x in enumerate((x1, x2)):
    p = sp.Poly(g[i], x1, x2, z)
    lead = {m: c for m, c in p.terms() if 2 * m[0] + 3 * m[1] + m[2] <= k[i]}
    want = {tuple(int(x == s) for s in (x1, x2, z)): coef[i][0], (0, 0, k[i]): coef[i][1]}
    assert lead == want, (lead, want)
assert [c for m, c in sp.Poly(g[2], x1, x2, z).terms() if 2 * m[0] + 3 * m[1] + m[2] <= 1] == [2]
print('главные члены V совпадают с формулами статьи')


# --- 2. Периодические решения h_i и число A -----------------------------
def area(T, rtol=1e-12):
    Q = [float(c[0]) for c in coef]; B = [float(c[1]) for c in coef]
    kw = dict(method='DOP853', rtol=rtol, atol=1e-14)
    Gam = [solve_ivp(lambda s, y, i=i: -(Q[i] + 2 * k[i]) * y - B[i] * (Q[i] * np.exp(-2 * Q[i] * s)
                     + 2 * k[i] * np.exp(-4 * s)), (0, T), [B[i]], dense_output=True, **kw).sol for i in (0, 1)]

    def rhs(t, y):
        d = [-(a[i] + Q[i] * np.exp(-2 * Q[i] * (T - t))) * y[i] + b[i] - Gam[i](T - t)[0] for i in (0, 1)]
        return [d[0], d[1], y[0] * d[1] - y[1] * d[0]]
    end = lambda y0: solve_ivp(rhs, (0, T), y0, max_step=T / 50, **kw).y[:, -1]
    e0, e1 = end([0, 0, 0]), end([1, 1, 0])
    h = [e0[i] / (1 - (e1[i] - e0[i])) for i in (0, 1)]
    return end([*h, 0])[2], h


A, h = area(T)
A_, _ = area(T, 1e-9)
print(f'T = 1: A = {A:.10f} (при меньшей точности {A_:.10f}), h(0) = {h[0]:.6f}, {h[1]:.6f}')
assert abs(A - A_) < 1e-8 and A > .02016
A01 = area(.1)[0]
print(f'T = 0.1: A = {A01:.4e}')
assert A01 < -2.9e-5
print('A(T):', {t: round(float(area(t)[0]), 5) for t in (.1, .15, .2, .5, 2.0, 5.0)})

# --- 3. Разложения (6.4) прямым интегрированием полной системы ----------
c_num = 0.0            # слагаемое c z^8 дает только O(z^8) и здесь отброшено
fs, Gs = data(sp.Integer(0))
pot0 = Potential(fs, Gs, (x1, x2, z), order=12, weights=[2, 3, 1])


def fn(x):
    d1, d2 = -a[0] * x[0] + b[0] * x[2]**2, -a[1] * x[1] + b[1] * x[2]**3
    return np.array([d1, d2, x[2]**2 * (x[1] * d1 - x[0] * d2) + c_num * x[2]**8])


def Gn(x):
    return np.array([[1., 0.], [0., 1.], [x[2]**2 * x[1], -x[2]**2 * x[0]]])


loop = Loop(pot0, fn, Gn, T)


def shift(y, zz):
    e = loop.period([y[0] + h[0] * zz**2, y[1] + h[1] * zz**3, zz])
    return e[0] - h[0] * e[2]**2, e[1] - h[1] * e[2]**3, e[2]


m = [np.exp(-a[i] * T - (1 - np.exp(-2 * float(coef[i][0]) * T)) / 2) for i in (0, 1)]
print(f'm1 = {m[0]:.5f}, m2 = {m[1]:.5f}')
print('   z    (z+ - z)/z^7   y1+/z^4   y2+/z^4   dz+/dy1/z^5  dz+/dy2/z^4  dy1+/dy1  dy2+/dy2')
rows = []
for zz in (.2, .14, .1):
    p0 = shift((0, 0), zz); d = 1e-4
    p1, p2 = shift((d, 0), zz), shift((0, d), zz)
    r = [(p0[2] - zz) / zz**7, p0[0] / zz**4, p0[1] / zz**4, (p1[2] - p0[2]) / d / zz**5,
         (p2[2] - p0[2]) / d / zz**4, (p1[0] - p0[0]) / d, (p2[1] - p0[1]) / d]
    rows.append(r); print(f'{zz:5.2f}  ' + '  '.join(f'{v:10.5f}' for v in r), flush=True)
rows = np.array(rows)
extr = rows[2, 0] + (rows[2, 0] - rows[1, 0]) * .1**2 / (.14**2 - .1**2)
print(f'экстраполяция (z+ - z)/z^7 при z -> 0: {extr:.6f};  -A = {-A:.6f}')
assert abs(extr + A) < 3e-4 and np.all(np.abs(rows[:, 1:5]) < 1)
assert np.allclose(rows[-1, 5:], m, atol=1e-3)
# --- 4. Другой знак sigma и период 0.1: направление смещения z меняется --
print('знак A(T) различен при T = 0.1 и T = 1: подбором T стабилизируются системы с sigma = 1 и sigma = -1')
print('Теорема 4: проверено')
