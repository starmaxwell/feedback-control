"""Общий модуль: потенциал (5.2), обратная связь (3.4) и оператор сдвига за период.

Данные задачи -- полиномиальные f и G в символьном виде (SymPy), положение
равновесия -- нуль.  Потенциал вычисляется как многочлен, усеченный по
взвешенной степени: оператор L действует на однородный многочлен степени j
делением на j.  Градиент p_t находится по формулам (3.6) совместным
интегрированием антиградиентной системы и уравнения в вариациях.
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp


class Potential:
    def __init__(self, f, G, xs, order, weights=None, Q=None):
        """order -- наибольшая взвешенная степень сохраняемых мономов; Q -- матрица из (5.2)."""
        self.Q = sp.Matrix(Q) if Q is not None else sp.eye(len(xs))
        self.xs, self.n, self.m = list(xs), len(xs), G.shape[1]
        self.order = order
        self.w = weights or [1] * self.n
        self.f, self.G = sp.Matrix(f), sp.Matrix(G)
        self._build()

    # --- операции над многочленами -------------------------------------
    def cut(self, e):
        p = sp.Poly(sp.expand(e), *self.xs)
        return sum(c * sp.prod([x**k for x, k in zip(self.xs, m)])
                   for m, c in p.terms()
                   if sum(w * k for w, k in zip(self.w, m)) <= self.order)

    def L(self, q):
        p = sp.Poly(sp.expand(q), *self.xs)
        return sum(c * sp.prod([x**k for x, k in zip(self.xs, m)]) / sum(m)
                   for m, c in p.terms() if sum(m) > 0)

    def grad(self, V):
        return sp.Matrix([sp.diff(V, x) for x in self.xs])

    def _inv(self):
        """(I + G'G)^{-1}: ряд Неймана около нуля, усеченный по order."""
        M = (sp.eye(self.m) + self.G.T * self.G).applyfunc(self.cut)
        A0 = M.subs({x: 0 for x in self.xs}).inv()
        D = (A0 * (M - A0.inv())).applyfunc(self.cut)
        S, P = sp.eye(self.m), sp.eye(self.m)
        while True:
            P = (-P * D).applyfunc(self.cut)
            if P.is_zero_matrix:
                return (S * A0).applyfunc(sp.expand)
            S += P

    def Delta(self, w):
        g = (self.G.T * w).applyfunc(self.cut)
        return self.cut((g.T * self.Minv * g)[0])

    def E(self, w):
        return self.cut((w.T * w)[0]) - self.Delta(w)

    def _build(self):
        self.Minv = self._inv()
        X = sp.Matrix(self.xs); r2 = sp.expand((X.T * self.Q * X)[0])
        self.Vf = sp.expand(r2 / 2 + self.L(self.cut((self.f.T * self.f)[0])))
        self.VfG = sp.expand(self.Vf + self.L(self.Delta(self.f + self.grad(self.Vf))))
        self.V = sp.expand(self.VfG + self.L(self.E(self.f + self.grad(self.VfG))))
        g = self.grad(self.V)
        n = self.n
        self._gH = sp.lambdify(self.xs, list(g) + [sp.diff(g[i], self.xs[j])
                               for i in range(n) for j in range(n)], 'math', cse=True)
        self._V = sp.lambdify(self.xs, self.V, 'math', cse=True)

    # --- численные значения --------------------------------------------
    def value(self, x):
        return float(self._V(*x))

    def gH(self, x):
        o = np.array(self._gH(*x), float)
        return o[:self.n], o[self.n:].reshape(self.n, self.n)

    def grad_p(self, x, s, rtol=1e-10, atol=1e-14):
        """grad(V o Phi_s)(x) = J_s' grad V(Phi_s(x)), s = T - t."""
        n = self.n
        if s <= 1e-15:
            return self.gH(x)[0]

        def rhs(_, w):
            g, H = self.gH(w[:n])
            return np.concatenate([-g, (-H @ w[n:].reshape(n, n)).ravel()])
        w = solve_ivp(rhs, (0, s), np.concatenate([x, np.eye(n).ravel()]),
                      method='LSODA', rtol=rtol, atol=atol).y[:, -1]
        return w[n:].reshape(n, n).T @ self.gH(w[:n])[0]


class Loop:
    """Замкнутая система.  f, G -- обычные функции (не обязательно многочлены)."""
    def __init__(self, pot, f, G, T, mode='law'):
        self.pot, self.f, self.G, self.T, self.mode = pot, f, G, T, mode

    def control(self, tau, x):
        f, G = self.f(x), self.G(x)
        if not np.any(x):
            return np.zeros(G.shape[1])
        lam, U = np.linalg.eigh(G.T @ G + (f @ f) * np.eye(G.shape[1]))
        s = self.T - tau if self.mode == 'law' else 0.0
        return -U @ ((U.T @ (G.T @ self.pot.grad_p(x, s))) / np.sqrt(lam))

    def rhs(self, tau, x):
        return self.f(x) + self.G(x) @ self.control(tau, x)

    def period(self, x, rtol=1e-11, atol=1e-16, dense=None):
        """Один период; при dense возвращаются моменты и состояния."""
        kw = {'max_step': self.T / dense} if dense else {}
        s = solve_ivp(self.rhs, (0, self.T), np.asarray(x, float), method='DOP853',
                      rtol=rtol, atol=atol, **kw)
        return (s.t, s.y) if dense else s.y[:, -1]
