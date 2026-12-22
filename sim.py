"""Численное интегрирование замкнутой системы для примеров 1 и 2 (Numba).

x1' = u1, x2' = u2, x3' = c(x3) (x2 u1 - x1 u2);  c = x3 (пример 1) или c = 1 (пример 2).
Обратная связь (3.4), grad p_t по формулам (3.6), метод Рунге -- Кутты 4-го порядка.
"""
import numpy as np
import sympy as sp
from numba import njit


def make_run(pot, deg):
    X = pot.xs
    g = [sp.diff(pot.V, x) for x in X]
    ex = [sp.N(sp.horner(e)) for e in g + [sp.diff(g[i], X[j]) for i, j in ((0,0), (0,1), (0,2), (1,1), (1,2), (2,2))]]
    r, e = sp.cse(ex)
    code = 'def gH(x, o):\n x1, x2, x3 = x[0], x[1], x[2]\n' + ''.join(f' {a} = {b}\n' for a, b in r) + ''.join(f' o[{i}] = {z}\n' for i, z in enumerate(e))
    ns = {}; exec(code, ns); gH = njit(ns['gH'])


    @njit
    def flow_rhs(s, d, o):
        gH(s, o)
        for i in range(3): d[i] = -o[i]
        for j in range(3):
            a, b, c = s[3+j], s[6+j], s[9+j]
            d[3+j] = -(o[3]*a + o[4]*b + o[5]*c); d[6+j] = -(o[4]*a + o[6]*b + o[7]*c); d[9+j] = -(o[5]*a + o[7]*b + o[8]*c)


    @njit
    def grad_p(x, tau):                 # формулы (3.6)
        s = np.zeros(12); s[:3] = x; s[3] = s[7] = s[11] = 1
        k = np.zeros((4, 12)); o = np.zeros(9)
        if tau > 1e-15:
            n = 6 + int(tau / .02); h = tau / n
            for _ in range(n):
                flow_rhs(s, k[0], o); flow_rhs(s + h/2*k[0], k[1], o); flow_rhs(s + h/2*k[1], k[2], o); flow_rhs(s + h*k[2], k[3], o)
                s = s + h/6 * (k[0] + 2*k[1] + 2*k[2] + k[3])
        gH(s, o)
        return s[3:6]*o[0] + s[6:9]*o[1] + s[9:12]*o[2]


    @njit
    def rhs(x, tau):                    # обратная связь (3.4): R = (G'G)^(1/2)
        q = grad_p(x, tau); c0 = x[2] if deg else 1.0; w1, w2 = c0*x[1], -c0*x[0]
        a, b = q[0] + w1*q[2], q[1] + w2*q[2]
        r = np.sqrt(1 + w1*w1 + w2*w2); c = -(w1*a + w2*b) / (r * (1 + r))
        u, v = -(a + c*w1), -(b + c*w2)
        return np.array([u, v, w1*u + w2*v])


    @njit
    def run(x, T, J, M, D):             # сетка сгущается к концу периода
        eps = 1e-2; tau = eps * (np.exp(np.log(T/eps + 1) * (1 - np.arange(M+1)/M)) - 1)
        out = np.zeros((J+1, 3)); out[0] = x; tr = np.zeros((M+1, 3))
        for j in range(J):
            if j == D: tr[0] = x
            for m in range(M):
                h = tau[m] - tau[m+1]
                a = rhs(x, tau[m]); b = rhs(x + h/2*a, tau[m] - h/2); c = rhs(x + h/2*b, tau[m] - h/2); d = rhs(x + h*c, tau[m+1])
                x = x + h/6 * (a + 2*b + 2*c + d)
                if j == D: tr[m+1] = x
            out[j+1] = x
        return out, tr
    return run
