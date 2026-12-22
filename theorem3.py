"""Теорема 3: потенциал (5.2) для полей eps*f, G удовлетворяет условиям теоремы 2.

Для случайных пар (A, G0) с неустойчивой матрицей A, удовлетворяющих условию (6.2),
вычисляется квадратичная часть потенциала и проверяется положительная
определенность квадратичной части функции d.  Вторая проверка -- линейная замена
переменных для случайных стабилизируемых пар, не удовлетворяющих (6.2).
"""
import numpy as np
from scipy.linalg import solve_continuous_are

rng = np.random.default_rng(3)


def hessian(A, G):
    n, m = G.shape; I = np.eye(n)
    P = G @ np.linalg.inv(np.eye(m) + G.T @ G) @ G.T
    H = I + A.T @ A; W = A + H
    H = H + W.T @ P @ W; W = A + H
    return H + W.T @ (I - P) @ W


def root(M):
    e, U = np.linalg.eigh(M)
    return U @ np.diag(np.sqrt(np.clip(e, 0, None))) @ U.T


def dmin(A, G):
    S = hessian(A, G); D = S @ (root(G @ G.T) @ S - A)
    return np.linalg.eigvalsh((D + D.T) / 2)[0]


def kernel(G):
    n, m = G.shape
    return np.linalg.svd(G.T)[2][m:].T


print('доля пар с d > 0 (условие (6.2) выполнено)')
for n, m in ((2, 1), (3, 1), (3, 2), (4, 1), (5, 2)):
    cnt, N, eps = {}, 0, (1, .1, .01, .001)
    while N < 300:
        A, G = 2 * rng.normal(size=(n, n)), rng.normal(size=(n, m)); Z = kernel(G)
        A = A - (np.linalg.eigvalsh(Z.T @ (A + A.T) @ Z / 2)[-1] + .3) * Z @ Z.T
        if max(np.linalg.eigvals(A).real) <= 0:
            continue
        N += 1
        for e in eps:
            cnt[e] = cnt.get(e, 0) + (dmin(e * A, G) > 0)
    print(f'n = {n}, m = {m}:', {e: round(cnt[e] / N, 3) for e in eps})
    assert cnt[.001] == N

print('стабилизируемые пары без условия (6.2): замена переменных')
N = good = 0
while N < 200:
    n, m = 3, 1
    A, G = rng.normal(size=(n, n)), rng.normal(size=(n, m)); Z = kernel(G)
    if np.linalg.eigvalsh(Z.T @ (A + A.T) @ Z)[-1] < 0 or max(np.linalg.eigvals(A).real) < 0:
        continue
    N += 1
    X = solve_continuous_are(A, G, np.eye(n), np.eye(m)); Y = np.linalg.inv(X)
    q = root(Y); qi = np.linalg.inv(q); A1, G1 = qi @ A @ q, qi @ G; Z = kernel(G1)
    assert np.linalg.eigvalsh(Z.T @ (A1 + A1.T) @ Z)[-1] < 0
    good += any(dmin(e * A1, G1) > 0 for e in 10.0**-np.arange(1, 8))
print(f'условие (6.2) обеспечено для {N} из {N}, d > 0 для {good} из {N}')
assert good == N
print('Теорема 3: проверено')
