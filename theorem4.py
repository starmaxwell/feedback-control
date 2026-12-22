"""Теорема 4 на случайных системах общего вида, n = 2 и n = 3, m = n - 1, T = 1.

Поля: G(0) ранга n - 1 с образом {x_n = 0}, G -- до второй степени, f -- члены второй
и третьей степени, Q -- случайная.  К f_n добавляется al*x_n^2, а если
этого недостаточно, то и be*x_n^3, чтобы delta(s) = -a s^3 + O(s^4), a >= 0.5, т.е. чтобы
было выполнено (6.4).  Проверяется, что решение с |x_n(0)| = 0.06 (0.02 при a > 2) сходится к нулю и что 1/x_n^2 возрастает
за период примерно на 2a, как следует из доказательства.  Потенциал (5.2) вычисляется
до членов четвертой степени: этого достаточно для главного члена delta.
"""
import numpy as np, sympy as sp, sys
from numba import njit
from gfs import Potential
def arr(p,X):
    P=sp.Poly(sp.expand(p),*X); t=P.terms()
    if P.is_zero: return np.zeros((1,len(X)),np.int64),np.zeros(1)
    return np.array([a for a,_ in t],np.int64),np.array([float(c) for _,c in t])
@njit
def gH(E,c,x,g,H):
    n=len(x); g[:]=0; H[:]=0
    for k in range(len(c)):
        for i in range(n):
            a=E[k,i]
            if a==0: continue
            v=c[k]*a
            for l in range(n):
                e=E[k,l]-(l==i)
                for _ in range(e): v*=x[l]
            g[i]+=v
            for j in range(n):
                b=E[k,j]-(j==i)
                if b<=0: continue
                w=c[k]*a*b
                for l in range(n):
                    e=E[k,l]-(l==i)-(l==j)
                    for _ in range(e): w*=x[l]
                H[i,j]+=w
@njit
def ev(E,c,x):
    r=0.
    for k in range(len(c)):
        v=c[k]
        for l in range(len(x)):
            for _ in range(E[k,l]): v*=x[l]
        r+=v
    return r
@njit
def gradp(E,c,x,tau,NF):
    n=len(x); z=x.copy(); J=np.eye(n); g=np.zeros(n); H=np.zeros((n,n))
    h=tau/NF
    if tau>1e-14:
        for _ in range(NF):
            gH(E,c,z,g,H); a=-g; A=-H@J
            gH(E,c,z+h/2*a,g,H); b=-g; B=-H@(J+h/2*A)
            gH(E,c,z+h/2*b,g,H); d=-g; D=-H@(J+h/2*B)
            gH(E,c,z+h*d,g,H); e=-g; F=-H@(J+h*D)
            z=z+h/6*(a+2*b+2*d+e); J=J+h/6*(A+2*B+2*D+F)
    gH(E,c,z,g,H)
    return J.T@g
@njit
def rhs(E,c,FE,Fc,ptr,x,tau,NF,m):
    n=len(x); f=np.zeros(n); G=np.zeros((n,m))
    for i in range(n):
        f[i]=ev(FE[ptr[i]:ptr[i+1]],Fc[ptr[i]:ptr[i+1]],x)
        for j in range(m):
            q=n+i*m+j; G[i,j]=ev(FE[ptr[q]:ptr[q+1]],Fc[ptr[q]:ptr[q+1]],x)
    p=gradp(E,c,x,tau,NF)
    lam,U=np.linalg.eigh(G.T@G+(f@f)*np.eye(m))
    return f-G@(U@((U.T@(G.T@p))/np.sqrt(lam)))
@njit
def run(E,c,FE,Fc,ptr,x,T,J,M,NF,m):
    n=len(x); out=np.zeros((J+1,n)); out[0]=x
    ta=T*(1-np.arange(M+1)/M)**2   # сгущение к концу периода
    for j in range(J):
        for k in range(M):
            h=ta[k]-ta[k+1]; tm=ta[k]-h/2
            a=rhs(E,c,FE,Fc,ptr,x,ta[k],NF,m); b=rhs(E,c,FE,Fc,ptr,x+h/2*a,tm,NF,m); d=rhs(E,c,FE,Fc,ptr,x+h/2*b,tm,NF,m); e=rhs(E,c,FE,Fc,ptr,x+h*d,ta[k+1],NF,m)
            x=x+h/6*(a+2*b+2*d+e)
        out[j+1]=x
        if np.max(np.abs(x))>.4: return out[:j+2]
    return out
def mons(X,d):
    from itertools import combinations_with_replacement as C
    return [sp.prod(t) for t in C(X,d)]
def system(rng,n):
    m=n-1; X=sp.symbols(f'x1:{n+1}'); r=lambda s:float(rng.normal()*s)
    G0=np.vstack([rng.normal(size=(m,m))*.4+np.eye(m),np.zeros((1,m))])
    G=sp.Matrix(n,m,lambda i,j:float(G0[i,j])+sum(r(.4)*q for q in mons(X,1))+sum(r(.4)*q for q in mons(X,2)))
    f=[sum(r(.3)*q for q in mons(X,2))+sum(r(.3)*q for q in mons(X,3)) for _ in range(n)]
    B=rng.normal(size=(n,n))*.5; Q=np.eye(n)+B@B.T
    return X,f,G,Q
def pack(X,f,G,Q):
    pot=Potential(f,G,X,4,Q=Q.tolist()); E,c=arr(pot.V,X)
    L=[arr(p,X) for p in list(f)+[G[i,j] for i in range(G.shape[0]) for j in range(G.shape[1])]]
    ptr=np.cumsum([0]+[len(a[1]) for a in L])
    return E,c,np.vstack([a[0] for a in L]),np.concatenate([a[1] for a in L]),ptr
def delta(P,s,T,m,n,M=60,NF=16):
    x=np.zeros(n); x[-1]=s
    for _ in range(200):
        y=run(*P,x,T,1,M,NF,m)[-1]; d=y[-1]-s; e=np.max(np.abs(y[:-1]-x[:-1])); x[:-1]=y[:-1]
        if e<1e-15: break
    return d
def coef(P,T,m,n,s=.02):
    a,b=delta(P,s,T,m,n),delta(P,-s,T,m,n); a2,b2=delta(P,s/2,T,m,n),delta(P,-s/2,T,m,n)
    e=lambda u,v,s:((u+v)/2/s**2,(u-v)/2/s**3)
    (p,q),(p2,q2)=e(a,b,s),e(a2,b2,s/2)
    return (4*p2-p)/3,(4*q2-q)/3

if __name__ == '__main__':
    T, J, bad = 1., 400, 0
    for n, seeds in ((2, (1, 2, 4, 5)), (3, (1, 2))):
        m = n - 1
        for seed in seeds:
            rng = np.random.default_rng(seed); X, f, G, Q = system(rng, n)
            def D(al, be):
                g = list(f); g[-1] = g[-1] + al*X[-1]**2 + be*X[-1]**3
                P = pack(X, g, G, Q); return coef(P, T, m, n), P
            al = be = 0.
            for _ in range(5):                      # подбор al и be
                for _ in range(8):
                    (d2, d3), P = D(al, be)
                    if abs(d2) < 1e-9: break
                    (e2, _), _ = D(al + 1e-3, be); al -= d2*1e-3/(e2 - d2)
                if d3 < -.499: break
                be += (-.5 - d3)/T
            a = -d3; r = .06 if a < 2 else .02
            x = rng.normal(size=n); x *= r/np.linalg.norm(x); x[-1] = r*np.sign(x[-1])
            o = run(*P, x, T, J, 60, 16, m); z = o[:, -1]; k = len(z) - 1
            rate = (1/z[k]**2 - 1/z[k//2]**2)/(k - k//2)/(2*a)
            ok = k == J and abs(d2) < 1e-9 and a > .499 and abs(rate - 1) < .15 and np.linalg.norm(o[-1]) < .8*np.linalg.norm(o[0])
            bad += not ok
            print(f'n={n} система {seed}: a={a:.4f}; |x|: {np.linalg.norm(o[0]):.4f} -> {np.linalg.norm(o[-1]):.4f}; прирост 1/x_n^2 за период, деленный на 2a: {rate:.3f}', 'верно' if ok else 'ОШИБКА', flush=True)
    sys.exit(bad)
