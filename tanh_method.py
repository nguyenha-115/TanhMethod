import itertools
import sympy as sp

x, t = sp.symbols('x t', real=True)
Y = sp.Symbol('Y')
mu, c = sp.symbols('mu c')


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


# PDE -> đa thức Y
def _D(expr, n):
    for _ in range(n):
        expr = sp.expand((1 - Y**2) * sp.diff(expr, Y))
    return expr


def reduce_to_Y(pde, u, U):
    reps = {}
    for d in pde.atoms(sp.Derivative):
        if d.expr != u:
            continue
        nx = sum(n for v, n in d.variable_count if v == x)
        nt = sum(n for v, n in d.variable_count if v == t)
        reps[d] = mu**(nx + nt) * (-c)**nt * _D(U, nx + nt)
    # thay đạo hàm cấp cao trước để không bị thay nhầm u bên trong
    expr = pde.subs(sorted(reps.items(), key=lambda kv: -_deriv_order(kv[0])))
    expr = expr.subs(u, U)
    return sp.expand(expr)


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
    U = sum(a[i] * Y**i for i in range(M + 1))
    if coth:
        U += sum(b[i - 1] * Y**(-i) for i in range(1, M + 1))

    expr = reduce_to_Y(pde, u, U)
    if coth:  # nhân để thành đa thức
        expr = sp.expand(expr * Y**(4 * M + 4))
    poly = sp.Poly(sp.numer(sp.together(expr)), Y)
    eqs = [e for e in poly.coeffs() if e != 0]
    unknowns = list(a) + list(b) + [mu, c] + list(params)
    if verbose:
        print(f'  Ansatz bậc M={M}, {len(eqs)} phương trình, {len(unknowns)} ẩn')

    sols = sp.solve(eqs, unknowns, dict=True)

    xi = mu * (x - c * t)
    results = []
    for s in sols:
        if s.get(mu, mu) == 0:
            continue
        if real_only and any(v.has(sp.I) for v in s.values()):
            continue                                   # bỏ nghiệm phức
        Us = U.subs(s)
        if sp.simplify(Us - Us.subs({Y: 0} if not coth else {Y: 1})) == 0:
            continue                                   # nghiệm hằng
        sol = sp.simplify(Us.subs(Y, sp.tanh(xi.subs(s))))
        # Khử trùng lặp: (mu, a_lẻ) và (-mu, -a_lẻ) cho cùng một nghiệm; với
        # tanh-coth, nhiều nghiệm chỉ là nghiệm tanh/coth với đối số gấp đôi
        # (nhận xét của Parkes 2010). So sánh bằng cách rút gọn hiệu số.
        if any(same_solution(sol, old) for _, old in results):
            continue
        results.append((s, sol))
    return results


# sech
S = sp.Symbol('S')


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
        reps[d] = (mu**(nx + nt) * (-c)**nt, pq)
    T = sp.Symbol('T')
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
    unknowns = list(a) + [mu, c] + list(params)
    if verbose:
        print(f'  Ansatz sech bậc M={M}, {len(eqs)} phương trình, {len(unknowns)} ẩn')
    sols = sp.solve(eqs, unknowns, dict=True)

    xi = mu * (x - c * t)
    results = []
    for s in sols:
        if s.get(mu, mu) == 0:
            continue
        if real_only and any(v.has(sp.I) for v in s.values()):
            continue
        Us = U.subs(s)
        if sp.simplify(Us - Us.subs(S, 0)) == 0:
            continue                                   # nghiệm hằng (gồm u = 0)
        sol = sp.simplify(Us.subs(S, sp.sech(xi.subs(s))))
        if any(same_solution(sol, old) for _, old in results):
            continue
        results.append((s, sol))
    return results


def same_solution(f, g):
    return sp.simplify((f - g).rewrite(sp.exp)) == 0


# Kiểm chứng
def verify(pde, u, sol, cond=None):
    if cond:
        pde = pde.subs({k: v for k, v in cond.items() if k in pde.free_symbols})
    r = pde.subs(u, sol).doit()
    r = sp.simplify(r.rewrite(sp.exp))
    return r == 0
