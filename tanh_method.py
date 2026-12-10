"""
Cài đặt phương pháp tanh (và tanh-coth) bằng SymPy
để tìm nghiệm sóng chạy (soliton, kink) của PDE phi tuyến dạng đa thức.

Các bước (theo Malfliet & Hereman 1996; Baldwin et al. 2004):
  1. Đổi biến sóng chạy  u(x,t) = U(xi),  xi = mu*(x - c*t)
  2. Đổi biến Y = tanh(xi):  d/dxi = (1 - Y^2) d/dY
  3. Cân bằng (balance) để tìm bậc M của đa thức
  4. Ansatz  U = sum_{i=0}^M a_i Y^i   (tanh-coth: thêm sum_{i=1}^M b_i Y^{-i})
  5. Thay vào, cho hệ số các lũy thừa của Y bằng 0  -> hệ đại số phi tuyến
  6. Giải hệ (sympy.solve), loại nghiệm tầm thường
  7. Kiểm chứng: thay nghiệm ngược vào PDE và rút gọn về 0
"""
import itertools
import sympy as sp

x, t = sp.symbols('x t', real=True)
Y = sp.Symbol('Y')
mu, c = sp.symbols('mu c')


# 1. Balance
def _deriv_order(d):
    """Cấp đạo hàm tổng của một Derivative u_{x..t..}."""
    return sum(n for _, n in d.variable_count)


def term_degrees(pde, u):
    """Bậc cao nhất theo Y của từng số hạng, dưới dạng (a, b) nghĩa là a*M + b.
    Với Y = tanh: mỗi lần lấy đạo hàm làm bậc tăng thêm 1."""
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
    """Tìm M nguyên dương sao cho ít nhất hai số hạng khác dạng (a,b)
    cùng đạt bậc cao nhất. Trả về danh sách các ứng viên M (có thể là phân số)."""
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


# 2. PDE -> đa thức Y
def _D(expr, n):
    """Áp dụng n lần toán tử d/dxi = (1 - Y^2) d/dY."""
    for _ in range(n):
        expr = sp.expand((1 - Y**2) * sp.diff(expr, Y))
    return expr


def reduce_to_Y(pde, u, U):
    """Thay u(x,t) = U(Y), Y = tanh(mu(x - c t)) vào PDE."""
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


# 3. Solver
def tanh_method(pde, u, M=None, coth=False, params=(), real_only=True,
                verbose=True):
    """
    pde    : biểu thức SymPy (= 0) theo u = Function('u')(x, t)
    M      : bậc ansatz; None -> tự động tính bằng balance
    coth   : True -> dùng ansatz tanh-coth (Wazwaz)
    params : các tham số của PDE mà ta cho phép ràng buộc (vd. nu, alpha)
    real_only : bỏ các nghiệm có hệ số phức
    Trả về danh sách nghiệm u(x,t) dạng biểu thức đóng.
    """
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


def same_solution(f, g):
    """True nếu f và g là cùng một hàm (sau khi viết lại theo exp)."""
    return sp.simplify((f - g).rewrite(sp.exp)) == 0


# 4. Kiểm chứng
def verify(pde, u, sol, cond=None):
    """Thay nghiệm vào PDE. Trả về True nếu rút gọn được về 0.
    cond: điều kiện trả về cùng nghiệm; cần khi dùng params (tham số của PDE
    bị ràng buộc, ví dụ nu = -a1/(2 mu))."""
    if cond:
        pde = pde.subs({k: v for k, v in cond.items() if k in pde.free_symbols})
    r = pde.subs(u, sol).doit()
    r = sp.simplify(r.rewrite(sp.exp))
    return r == 0
