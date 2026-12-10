"""Kiểm chứng nhận xét của Parkes (2010) bằng máy: mọi nghiệm tanh-coth
hoặc trùng một nghiệm tanh, hoặc là nghiệm tanh sau khi thay tanh -> coth."""
import sympy as sp
from tanh_method import x, t, tanh_method, same_solution
u = sp.Function('u')(x, t)

def check(name, pde):
    base = [s for _, s in tanh_method(pde, u, verbose=False)]
    mu = sp.Symbol('mu')
    coth_versions = [s.replace(sp.tanh, lambda z: sp.coth(z)) for s in base]
    # Parkes: đối số gấp đôi -> nếu mu là tham số tự do, thử thêm mu -> 2 mu
    coth_versions += [s.subs(mu, 2*mu) for s in coth_versions if s.has(mu)]
    tc = [s for _, s in tanh_method(pde, u, coth=True, verbose=False)]
    new = 0
    for s in tc:
        if any(same_solution(s, b) for b in base):
            kind = 'trùng nghiệm tanh'
        elif any(same_solution(s, b) for b in coth_versions):
            kind = 'tanh -> coth (có thể kèm đối số x2)'
        else:
            kind = 'MỚI THẬT SỰ'; new += 1
        print(f'   {kind:42s} {s}')
    print(f'{name}: tanh {len(base)} nghiệm, tanh-coth {len(tc)} nghiệm, mới thật sự: {new}\n')

check('Allen-Cahn', u.diff(t) - u.diff(x, 2) - u + u**3)
check('Burgers nu=1', u.diff(t) + u*u.diff(x) - u.diff(x, 2))
check('KdV', u.diff(t) + 6*u*u.diff(x) + u.diff(x, 3))
