"""Thử nghiệm bổ sung: Kuramoto-Sivashinsky, Fisher tổng quát (balance), tanh-coth cho Allen-Cahn."""
import time
import sympy as sp
from tanh_method import x, t, tanh_method, balance, verify

u = sp.Function('u')(x, t)


def run(title, pde, **kw):
    print('---', title)
    t0 = time.time()
    for s, sol in tanh_method(pde, u, **kw):
        print(' ', sol, '|', verify(pde, u, sol, s))
    print(f'  thời gian: {time.time() - t0:.2f}s')


if __name__ == '__main__':
    run('Kuramoto-Sivashinsky u_t + u u_x + u_xx + u_xxxx = 0',
        u.diff(t) + u*u.diff(x) + u.diff(x, 2) + u.diff(x, 4))

    print('--- Fisher tổng quát u_t - u_xx - u(1 - u^4) = 0')
    gf = u.diff(t) - u.diff(x, 2) - u*(1 - u**4)
    print('  Các ứng viên M:', balance(gf, u))

    run('tanh-coth Allen-Cahn u_t - u_xx - u + u^3 = 0',
        u.diff(t) - u.diff(x, 2) - u + u**3, coth=True)
