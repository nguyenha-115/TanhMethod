"""Kiểm chứng nhận xét của Parkes bằng máy: mọi nghiệm tanh-coth
hoặc trùng một nghiệm tanh, hoặc là nghiệm tanh sau khi thay tanh -> coth."""
import sympy as sp
from tanh_method import x, t, c1, c2, Delta, tanh_method, same_solution
u = sp.Function('u')(x, t)

def check(name, pde):
    base = [s for _, s in tanh_method(pde, u, verbose=False)]
    coth_versions = [s.replace(sp.tanh, lambda z: sp.coth(z)) for s in base]
    # Parkes: đối số gấp đôi xi -> 2 xi, tức (c1, c2, Delta) -> (2 c1, 2 c2, 2 Delta)
    double = {c1: 2*c1, c2: 2*c2, Delta: 2*Delta}
    coth_versions += [s.subs(double, simultaneous=True) for s in coth_versions
                      if s.has(c1) or s.has(c2)]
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
