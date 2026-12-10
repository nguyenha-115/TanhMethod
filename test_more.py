import time, sympy as sp
from tanh_method import x, t, tanh_method, balance, verify
u = sp.Function('u')(x, t)

print("--- Kuramoto-Sivashinsky u_t + u u_x + u_xx + u_xxxx = 0")
ks = u.diff(t) + u*u.diff(x) + u.diff(x,2) + u.diff(x,4)
t0=time.time()
for s, sol in tanh_method(ks, u):
    print(' ', sol, verify(ks,u,sol))
print('  time', time.time()-t0)

print("--- generalized Fisher u_t - u_xx - u(1-u^4)")
gf = u.diff(t) - u.diff(x,2) - u*(1-u**4)
print('  M candidates', balance(gf, u))

print("--- tanh-coth Allen-Cahn")
ac = u.diff(t) - u.diff(x, 2) - u + u**3
t0=time.time()
for s, sol in tanh_method(ac, u, coth=True):
    print(' ', sol, '|', verify(ac,u,sol))
print('  time', time.time()-t0)
