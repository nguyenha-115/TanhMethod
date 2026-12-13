"""Chạy phương pháp tanh trên các PDE kinh điển và kiểm chứng nghiệm."""
import time
import sympy as sp
from tanh_method import x, t, tanh_method, sech_method, verify

u = sp.Function('u')(x, t)
nu, alpha, beta = sp.symbols('nu alpha beta', positive=True)

examples = {
    'KdV:  u_t + 6 u u_x + u_xxx = 0':
        (u.diff(t) + 6*u*u.diff(x) + u.diff(x, 3), {}),
    'Burgers:  u_t + u u_x - nu u_xx = 0':
        (u.diff(t) + u*u.diff(x) - nu*u.diff(x, 2), {}),
    'Fisher:  u_t - u_xx - u(1-u) = 0':
        (u.diff(t) - u.diff(x, 2) - u*(1 - u), {}),
    'Allen-Cahn:  u_t - u_xx - u + u^3 = 0':
        (u.diff(t) - u.diff(x, 2) - u + u**3, {}),
    'KdV-Burgers:  u_t + u u_x - alpha u_xx + beta u_xxx = 0':
        (u.diff(t) + u*u.diff(x) - alpha*u.diff(x, 2) + beta*u.diff(x, 3), {}),
    'mKdV (defocusing):  u_t - 6 u^2 u_x + u_xxx = 0':
        (u.diff(t) - 6*u**2*u.diff(x) + u.diff(x, 3), {}),
    'mKdV (focusing):  u_t + 6 u^2 u_x + u_xxx = 0':
        (u.diff(t) + 6*u**2*u.diff(x) + u.diff(x, 3), {}),
}

if __name__ == '__main__':
    for name, (pde, kw) in examples.items():
        print('=' * 70)
        print(name)
        t0 = time.time()
        try:
            res = tanh_method(pde, u, **kw)
        except ValueError as e:
            print('  ', e)
            continue
        if not res:
            print('  -> Không tìm được nghiệm dạng đa thức tanh')
        for s, sol in res:
            ok = verify(pde, u, sol, s)
            print(f'  u = {sol}')
            print(f'     điều kiện: {s}   | kiểm chứng: {ok}')
        print(f'  thời gian: {time.time() - t0:.2f}s')

    # Phương pháp sech: giải mKdV hội tụ (tanh không tìm được nghiệm thực)
    print('=' * 70)
    print('Phương pháp sech')
    for name in ['KdV:  u_t + 6 u u_x + u_xxx = 0',
                 'mKdV (focusing):  u_t + 6 u^2 u_x + u_xxx = 0']:
        pde = examples[name][0]
        print(name)
        t0 = time.time()
        for s, sol in sech_method(pde, u):
            print(f'  u = {sol}')
            print(f'     điều kiện: {s}   | kiểm chứng: {verify(pde, u, sol, s)}')
        print(f'  thời gian: {time.time() - t0:.2f}s')
