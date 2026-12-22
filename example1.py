"""Пример 1: x1' = u1, x2' = u2, x3' = x3 (x2 u1 - x1 u2); потенциал (5.2), число A(T), сходимость, рис. 1.

В (5.2) x.Qx = (x1 + x3)^2 + 2 (x2 + x3)^2 + x3^2.
"""
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gfs import Potential
from sim import make_run

X = x1, x2, x3 = sp.symbols('x1 x2 x3')
G = sp.Matrix([[1, 0], [0, 1], [x2 * x3, -x1 * x3]])
Q = sp.Matrix([[1, 0, 1], [0, 2, 2], [1, 2, 4]])
pot = Potential([0, 0, 0], G, X, order=12, Q=Q)
S = sp.hessian(pot.V, X).subs({v: 0 for v in X})
print('8 S =', (8 * S).tolist())
assert sp.Poly(pot.V, *X).homogeneous_order() is None and all(sum(m) % 2 == 0 for m in sp.Poly(pot.V, *X).monoms())


# --- 1. Ряд A(T) (точная арифметика) ---------------------------------------
def series(N=7):
    th = sp.Symbol('theta')
    P = [S * (-2 * S)**k / sp.factorial(k) for k in range(N + 1)]        # S exp(-2(T-t)S)
    A = [p[:2, :2] * (1 - th)**k for k, p in enumerate(P)]; b = [p[:2, 2] * (1 - th)**k for k, p in enumerate(P)]
    H, part, inv = [], sp.zeros(2, 1), A[0].inv()
    for k in range(N):
        r = sp.zeros(2, 1) - b[k] - A[0] * part
        for j in range(k): r -= A[k-j] * H[j]
        ck = inv * r.applyfunc(lambda e: sp.integrate(sp.expand(e), (th, 0, 1)))
        H.append((part + ck).applyfunc(sp.expand))
        part = (r - A[0] * ck).applyfunc(lambda e: sp.integrate(sp.expand(e), th))
    out = []
    for k in range(N):
        e = sum(H[i][0] * sp.diff(H[k-i][1], th) - H[i][1] * sp.diff(H[k-i][0], th) for i in range(k + 1))
        out.append(sp.integrate(sp.expand(e), (th, 0, 1)))
    return out


ser = series()
print('коэффициенты A(T) при T^0, T^1, ...:', ser, [float(z) for z in ser])
assert ser[:5] == [0] * 5 and ser[5] > 0

# --- 2. A(T) из периодического решения линейных уравнений для h_1, h_2 ---------------
Sn = np.array(S, float); lam, U = np.linalg.eigh(Sn)


def area(T, n=4000):
    eps = .02 / lam[-1]; tau = eps * (np.exp(np.log(T/eps + 1) * (1 - np.arange(n+1)/n)) - 1)
    F = lambda s, z: -(((U * lam * np.exp(-2*lam*s)) @ U.T)[:2] @ np.vstack([z, [0, 0, 1]]))
    z = np.array([[1., 0, 0], [0, 1, 0]]); Z = [z]
    for i in range(n):
        h = tau[i] - tau[i+1]; m = (tau[i] + tau[i+1]) / 2
        a = F(tau[i], z); b = F(m, z + h/2*a); c = F(m, z + h/2*b); d = F(tau[i+1], z + h*c)
        z = z + h/6 * (a + 2*b + 2*c + d); Z.append(z)
    h0 = np.linalg.solve(np.eye(2) - z[:, :2], z[:, 2]); H = np.array([q[:, :2] @ h0 + q[:, 2] for q in Z])
    d = np.diff(H, axis=0); m = (H[1:] + H[:-1]) / 2
    return (m[:, 0]*d[:, 1] - m[:, 1]*d[:, 0]).sum(), h0, H


for T in (.01, .02): print(f'A({T})/T^5 = {area(T)[0]/T**5:.3f}')
for T in (.1, .5, 1., 2., 3., 5.): print(f'A({T}) = {area(T)[0]:.5f}')
assert all(area(T, 1500)[0] > 0 for T in np.linspace(.05, 10, 60))

# --- 3. Полная замкнутая система --------------------------------------------
run = make_run(pot, True); T = 2.; A, h0, H = area(T)
for z in (.2, .1):
    o, _ = run(np.array([h0[0]*z, h0[1]*z, z]), T, 30, 160, -1)
    print(f'x3 = {z}: -(x3+ - x3)/x3^3 = {-(o[-1,2]-o[-2,2])/o[-2,2]**3:.5f},  A(2) = {A:.5f}')
o, _ = run(np.array([0., 0., 1.]), T, 1000, 120, -1)
print('x3(jT):', {j: round(float(o[j, 2]), 4) for j in (0, 1, 10, 100, 400, 1000)}, ' (2Aj)^(-1/2):', (2*A*1000)**-.5)
o2, _ = run(np.array([0., 0., 1.]), T, 100, 240, -1); print('сгущение сетки:', abs(o2[100] - o[100]).max())
rng = np.random.default_rng(0)
for _ in range(8):
    y = rng.uniform(-.6, .6, 3); q, _ = run(y, T, 400, 100, -1); print(np.round(y, 2), '->', np.round(q[-1], 4)); assert np.linalg.norm(q[-1]) < .45
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 10, 'pdf.fonttype': 42})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 1.7))
ax[0].plot(H[:, 0], H[:, 1], 'k-', lw=1.3)
k = 1500; ax[0].annotate('', H[k+60], H[k], arrowprops=dict(arrowstyle='-|>', color='k'))
ax[0].set(xlabel=r'$h_1$', ylabel=r'$h_2$', xticks=(-.15, -.1, -.05), yticks=(-.2, -.1, 0))
ax[1].plot(range(1001), o[:, 2], 'k-', lw=1.3); ax[1].set(xlim=(0, 1000), ylim=(0, 1.05), xlabel=r'$j$', ylabel=r'$x_3(jT)$')
fig.tight_layout(pad=.4, w_pad=2.5); fig.savefig('fig_example1.pdf')
print('Пример 1: проверено')
