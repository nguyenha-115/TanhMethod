import itertools
import random
import sympy as sp

x, t = sp.symbols('x t', real=True)
T = sp.Symbol('T')  # T = tanh ξ (ký hiệu theo báo cáo)
# Biến sóng theo báo cáo: xi = c1*x + c2*t + Delta, khi đó d/dx = c1 d/dxi, d/dt = c2 d/dxi
c1, c2 = sp.symbols('c1 c2')
Delta = sp.Symbol('Delta')
xi = c1 * x + c2 * t + Delta


# Balance
def _deriv_order(d):
    return sum(n for _, n in d.variable_count)


def term_degrees(pde, u):
    degs = []
    for term in sp.Add.make_args(sp.expand(pde)):
        a, b = 0, 0
        for f in sp.Mul.make_args(term):
            base, p = f.as_base_exp()
            if base == u:
                a += p
            elif isinstance(base, sp.Derivative) and base.expr == u:
                a += p
                b += p * _deriv_order(base)
        if a > 0:
            degs.append((a, b, term))
    return degs


def balance(pde, u):
    degs = term_degrees(pde, u)
    lin = sorted({(a, b) for a, b, _ in degs})
    cands = set()
    for (a1, b1), (a2, b2) in itertools.combinations(lin, 2):
        if a1 == a2:
            continue
        M = sp.Rational(b2 - b1, a1 - a2)
        if M <= 0:
            continue
        top = max(a * M + b for a, b in lin)
        if a1 * M + b1 == top:
            cands.add(M)
    return sorted(cands)


# PDE -> đa thức theo T, dùng d/dξ = (1 - T^2) d/dT
def _D(expr, n):
    for _ in range(n):
        expr = sp.expand((1 - T**2) * sp.diff(expr, T))
    return expr


def reduce_to_T(pde, u, U):
    reps = {}
    for d in pde.atoms(sp.Derivative):
        if d.expr != u:
            continue
        nx = sum(n for v, n in d.variable_count if v == x)
        nt = sum(n for v, n in d.variable_count if v == t)
        reps[d] = c1**nx * c2**nt * _D(U, nx + nt)
    # thay đạo hàm cấp cao trước để không bị thay nhầm u bên trong
    expr = pde.subs(sorted(reps.items(), key=lambda kv: -_deriv_order(kv[0])))
    expr = expr.subs(u, U)
    return sp.expand(expr)


# Giải hệ đại số
def solve_system(eqs, unknowns):
    """Giải hệ theo các ẩn (trong đó có c1, c2) và trả về các bộ nghiệm dạng dict.

    sp.solve không ổn định khi c1, c2 là hai ẩn riêng (Allen-Cahn bị treo), nên khi giải
    ta đặt tạm c2 = -c1*v (luôn có c1 != 0 vì nghiệm c1 = 0 bị loại), rồi đổi ngược
    v = -c2/c1 để kết quả viết theo c1, c2 như trong báo cáo.
    """
    # Dùng Symbol thường (không dùng Dummy: thứ tự biến khác làm sp.solve chậm hẳn),
    # đặt tên tránh trùng tham số của PDE.
    names = {str(sym) for e in eqs for sym in e.free_symbols}
    name = 'v'
    while name in names:
        name += '_'
    v = sp.Symbol(name)
    eqs_v = [sp.expand(e.subs(c2, -c1 * v)) for e in eqs]
    unknowns_v = [v if u == c2 else u for u in unknowns]
    out = []
    for s in sp.solve(eqs_v, unknowns_v, dict=True):
        c1_val = s.get(c1, c1)
        if c1_val == 0:
            out.append({k: val for k, val in s.items() if k != v})
            continue
        v_val = s.pop(v, None)
        back = {v: -c2 / c1}
        new = {k: sp.simplify(val.subs(back).subs(c1, c1_val)) for k, val in s.items()}
        if v_val is not None:
            new[c2] = sp.simplify(-c1_val * v_val.subs(back))
        out.append(new)
    return out


# Solver
def tanh_method(pde, u, M=None, coth=False, params=(), real_only=True,
                verbose=True):
    if M is None:
        cands = balance(pde, u)
        if verbose:
            print('  Balance -> M =', cands)
        ints = [m for m in cands if m.is_integer]
        if not ints:
            raise ValueError(f'M không nguyên {cands}: cần đổi biến u = v^(1/M) trước.')
        M = int(ints[0])

    a = sp.symbols(f'a0:{M + 1}')
    b = sp.symbols(f'b1:{M + 1}') if coth else ()
    U = sum(a[i] * T**i for i in range(M + 1))
    if coth:
        U += sum(b[i - 1] * T**(-i) for i in range(1, M + 1))

    expr = reduce_to_T(pde, u, U)
    if coth:  # nhân để thành đa thức
        expr = sp.expand(expr * T**(4 * M + 4))
    poly = sp.Poly(sp.numer(sp.together(expr)), T)
    eqs = [e for e in poly.coeffs() if e != 0]
    unknowns = list(a) + list(b) + [c1, c2] + list(params)
    if verbose:
        print(f'  Ansatz bậc M={M}, {len(eqs)} phương trình, {len(unknowns)} ẩn')

    sols = solve_system(eqs, unknowns)

    results = []
    for s in sols:
        if s.get(c1, c1) == 0:                         # c1 = 0: không phải sóng theo x
            continue
        if real_only and any(v.has(sp.I) for v in s.values()):
            continue                                   # bỏ nghiệm phức
        Us = U.subs(s)
        if sp.simplify(Us - Us.subs({T: 0} if not coth else {T: 1})) == 0:
            continue                                   # nghiệm hằng
        # rút gọn theo T trước rồi mới thay T = tanh(xi): nhanh hơn nhiều khi có Delta
        sol = sp.simplify(Us).subs(T, sp.tanh(xi.subs(s)))
        # Khử trùng lặp: (c1, c2, a_lẻ) và (-c1, -c2, -a_lẻ) cho cùng một nghiệm; với
        # tanh-coth, nhiều nghiệm chỉ là nghiệm tanh/coth với đối số gấp đôi
        # (nhận xét của Parkes 2010). So sánh bằng cách rút gọn hiệu số.
        if any(same_solution(sol, old) for _, old in results):
            continue
        results.append((s, sol))
    return results


# sech
S = sp.Symbol('S')  # S = sech ξ


def _Dsech(pq):
    """Áp dụng d/dxi lên p(S) + T q(S) (dùng T' = S^2, S' = -S T)."""
    p, q = pq
    new_p = sp.expand(S**2 * q - S * (1 - S**2) * sp.diff(q, S))
    new_q = sp.expand(-S * sp.diff(p, S))
    return new_p, new_q


def balance_sech(pde, u):
    """Cân bằng cho ansatz sech: đạo hàm cấp n làm bậc theo S tăng 2*ceil(n/2)
    (cấp lẻ chỉ thêm thừa số T, không tăng bậc S)."""
    degs = []
    for term in sp.Add.make_args(sp.expand(pde)):
        a, b = 0, 0
        for f in sp.Mul.make_args(term):
            base, p = f.as_base_exp()
            if base == u:
                a += p
            elif isinstance(base, sp.Derivative) and base.expr == u:
                a += p
                b += p * 2 * ((_deriv_order(base) + 1) // 2)
        if a > 0:
            degs.append((a, b))
    cands = set()
    for (a1, b1), (a2, b2) in itertools.combinations(sorted(set(degs)), 2):
        if a1 == a2:
            continue
        M = sp.Rational(b2 - b1, a1 - a2)
        if M > 0 and a1 * M + b1 == max(a * M + b for a, b in degs):
            cands.add(M)
    return sorted(cands)


def reduce_to_S(pde, u, U):
    reps = {}
    for d in pde.atoms(sp.Derivative):
        if d.expr != u:
            continue
        nx = sum(n for v, n in d.variable_count if v == x)
        nt = sum(n for v, n in d.variable_count if v == t)
        pq = (U, sp.Integer(0))
        for _ in range(nx + nt):
            pq = _Dsech(pq)
        reps[d] = (c1**nx * c2**nt, pq)
    # T = tanh ξ (cùng ký hiệu T ở mức module)
    sub = {d: k * (pq[0] + T * pq[1]) for d, (k, pq) in reps.items()}
    expr = pde.subs(sorted(sub.items(), key=lambda kv: -_deriv_order(kv[0])))
    expr = sp.expand(expr.subs(u, U))
    # rút gọn T^2 = 1 - S^2
    poly = sp.Poly(expr, T)
    p = q = sp.Integer(0)
    for (k,), co in poly.terms():
        base = (1 - S**2)**(k // 2)
        if k % 2:
            q += co * base
        else:
            p += co * base
    return sp.expand(p), sp.expand(q)


def sech_method(pde, u, M=None, params=(), real_only=True, verbose=True):
    if M is None:
        cands = balance_sech(pde, u)
        if verbose:
            print('  Balance (sech) -> M =', cands)
        ints = [m for m in cands if m.is_integer]
        if not ints:
            raise ValueError(f'M không nguyên {cands}: cần đổi biến trước.')
        M = int(ints[0])

    a = sp.symbols(f'a0:{M + 1}')
    U = sum(a[i] * S**i for i in range(M + 1))
    p, q = reduce_to_S(pde, u, U)
    eqs = [e for e in sp.Poly(p, S).coeffs() + sp.Poly(q, S).coeffs() if e != 0]
    unknowns = list(a) + [c1, c2] + list(params)
    if verbose:
        print(f'  Ansatz sech bậc M={M}, {len(eqs)} phương trình, {len(unknowns)} ẩn')
    sols = solve_system(eqs, unknowns)

    results = []
    for s in sols:
        if s.get(c1, c1) == 0:                         # c1 = 0: không phải sóng theo x
            continue
        if real_only and any(v.has(sp.I) for v in s.values()):
            continue
        Us = U.subs(s)
        if sp.simplify(Us - Us.subs(S, 0)) == 0:
            continue                                   # nghiệm hằng (gồm u = 0)
        sol = sp.simplify(Us).subs(S, sp.sech(xi.subs(s)))
        if any(same_solution(sol, old) for _, old in results):
            continue
        results.append((s, sol))
    return results


def same_solution(f, g):
    """f, g là cùng một họ nghiệm (Delta chạy trên R) nếu chúng trùng nhau tại Delta = 0:
    nếu F(c1 x + c2 t) = G(k(c1 x + c2 t)) thì F(xi + Delta) = G(k xi + k Delta).
    Nhờ vậy bắt được cả hai loại trùng lặp: đổi dấu xi (bộ (c1, c2, a_lẻ) và
    (-c1, -c2, -a_lẻ)) và đối số gấp đôi của tanh-coth (nhận xét của Parkes 2010).
    Khi c1 đã xác định còn c2 là tham số tự do, đổi dấu xi phải kèm c2 -> -c2."""
    f, g = f.subs(Delta, 0), g.subs(Delta, 0)
    cands = [g]
    if c2 in g.free_symbols and c1 not in g.free_symbols:
        cands.append(g.subs(c2, -c2))
    return any(_same(f, h) for h in cands)


def _same(f, g):
    d = f - g
    # Thử số trước: hiệu khác 0 tại một điểm ngẫu nhiên thì chắc chắn khác nhau,
    # tránh gọi simplify (rất chậm) trên hai nghiệm khác nhau.
    rng = random.Random(0)
    for _ in range(3):
        v = complex(d.subs({sym: rng.uniform(0.3, 0.9) for sym in d.free_symbols}).evalf())
        if abs(v) > 1e-8:
            return False
    return sp.simplify(d.rewrite(sp.exp)) == 0


# Kiểm chứng
def verify(pde, u, sol, cond=None):
    if cond:
        pde = pde.subs({k: v for k, v in cond.items() if k in pde.free_symbols})
    r = pde.subs(u, sol).doit()
    r = sp.simplify(r.rewrite(sp.exp))
    return r == 0
