"""Пример 2 (маятник): V, матрицы S и M, убывание потенциала, рис. 1."""
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import brentq
from gfs import Potential, Loop

x1, x2 = sp.symbols('x1 x2')
ORDER, T, X0 = 16, 2.7, np.array([.5, 0.])
sin = sum((-1)**j * x1**(2 * j + 1) / sp.factorial(2 * j + 1) for j in range(ORDER // 2 + 1))
G = sp.Matrix([0, 1])
pot = Potential([x2, -sin], G, (x1, x2), order=ORDER)

# --- 1. Квадратичная часть ----------------------------------------------
quad = lambda V: sum(c * x1**m[0] * x2**m[1] for m, c in sp.Poly(V, x1, x2).terms() if sum(m) == 2)
r2, w = x1**2 + x2**2, (2 * x2 - x1)**2
assert sp.expand(quad(pot.Vf) - r2) == 0
assert sp.expand(quad(pot.VfG) - r2 - w / 4) == 0
assert sp.expand(quad(pot.V) - r2 - sp.Rational(25, 8) * x1**2 - sp.Rational(5, 4) * w) == 0
S = np.array(sp.hessian(quad(pot.V), (x1, x2)), float)
A, P = np.array([[0, 1], [-1, 0.]]), np.diag([0, 1.])
print('S =', S.tolist())
ev = np.linalg.eigvals(A - P @ S)
print('u_grad: собственные числа', np.sort(ev), ' -6+2*sqrt(10) =', -6 + 2 * 10**.5)
assert abs(max(ev) + 6 - 2 * 10**.5) < 1e-9

# --- 2. Матрица M и отношение V за период --------------------------------
lam, U = np.linalg.eigh(S)


def M_(T):
    C = lambda t: U @ np.diag(lam * np.exp(-2 * lam * (T - t))) @ U.T
    r = lambda t, y: ((A - P @ C(t)) @ y.reshape(2, 2)).ravel()
    return solve_ivp(r, (0, T), np.eye(2).ravel(), method='DOP853', rtol=1e-12, atol=1e-14).y[:, -1].reshape(2, 2)


ratio = lambda T: eigh(M_(T).T @ S @ M_(T), S, eigvals_only=True)[-1]
print('M =', M_(T).round(3).tolist(), f' наибольшее собственное число S^-1 M^T S M = {ratio(T):.5f}')
assert ratio(T) < .73
t1, t2 = brentq(lambda t: ratio(t) - 1, 2.1, 2.5), brentq(lambda t: ratio(t) - 1, 3.0, 3.3)
print(f'потенциал убывает за один период при T из ({t1:.4f}, {t2:.4f})')
assert t1 < 2.3 and t2 > 3.1 and max(ratio(t) for t in np.linspace(2.3, 3.1, 33)) < 1

# --- 3. Нелинейная система, рис. 1 ---------------------------------------
fn = lambda x: np.array([x[1], -np.sin(x[0])])
Gn = lambda x: np.array([[0.], [1.]])
V0 = pot.value(X0)


def run(mode, n):
    lp, x, ts, Vs, ends = Loop(pot, fn, Gn, T, mode), X0, [], [], [1.]
    for j in range(n):
        t, y = lp.period(x, rtol=1e-8, atol=1e-11, dense=120)
        ts.append(j + t / T); Vs.append([pot.value(q) / V0 for q in y.T]); x = y[:, -1]
        ends.append(Vs[-1][-1])
    return np.concatenate(ts), np.concatenate(Vs), ends


t, V, e = run('law', 5)
tu, Vu, eu = run('grad', 2)
print('управление (3.4): V(x(jT))/V(x0) =', np.round(e, 4).tolist())
print('u_grad:      V(x(jT))/V(x0) =', np.round(eu, 3).tolist())
assert np.allclose(np.round(e[1:], 3), [.619, .344, .180, .098, .062], atol=1.1e-3) and eu[2] > 8

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 11, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(6, 2.7))
ax.plot(t, V, 'k-', lw=1.3, label=r'$\widehat{u}$')
ax.plot(tu, Vu, 'k--', lw=1.3, label=r'$u_\nabla$')
ax.plot(range(6), e, 'ko', ms=4)
ax.set(xlim=(0, 5), ylim=(0, 4), xlabel=r'$t/T$', ylabel=r'$V(x(t))/V(\mathrm{x}_0)$')
ax.legend(frameon=False, loc='upper right')
fig.tight_layout(pad=.4)
fig.savefig('fig_pendulum.pdf')
print('рисунок сохранен: fig_pendulum.pdf')
print('Пример 2: проверено')
