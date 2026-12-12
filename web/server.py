import argparse
import itertools
import json
import multiprocessing as mp
import os
import queue
import re
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATIC = os.path.join(HERE, 'static')
sys.path.insert(0, ROOT)

import numpy as np                                     # noqa: E402
import sympy as sp                                     # noqa: E402
from sympy.parsing.sympy_parser import (               # noqa: E402
    convert_xor, implicit_multiplication, parse_expr, standard_transformations)

import tanh_method as tm                               # noqa: E402

U = sp.Function('u')(tm.x, tm.t)

PRESETS = [
    {'name': 'KdV', 'pde': 'u_t + 6*u*u_x + u_xxx', 'method': 'tanh'},
    {'name': 'Burgers', 'pde': 'u_t + u*u_x - nu*u_xx', 'method': 'tanh'},
    {'name': 'Fisher', 'pde': 'u_t - u_xx - u*(1 - u)', 'method': 'tanh'},
    {'name': 'Allen-Cahn', 'pde': 'u_t - u_xx - u + u^3', 'method': 'tanh'},
    {'name': 'KdV-Burgers', 'pde': 'u_t + u*u_x - alpha*u_xx + beta*u_xxx', 'method': 'tanh'},
    {'name': 'mKdV (defocusing)', 'pde': 'u_t - 6*u^2*u_x + u_xxx', 'method': 'tanh'},
    {'name': 'mKdV (focusing)', 'pde': 'u_t + 6*u^2*u_x + u_xxx', 'method': 'sech'},
    {'name': 'Kuramoto-Sivashinsky (bậc 4)', 'pde': 'u_t + u*u_x + u_xx + u_xxxx', 'method': 'tanh'},
    {'name': 'Kawahara (bậc 5)', 'pde': 'u_t + u*u_x + u_xxx - u_xxxxx', 'method': 'tanh'},
]

#  phân tích PDE
FUNCS = {n: getattr(sp, n) for n in
         ['sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'coth', 'sech', 'csch',
          'exp', 'log', 'sqrt', 'pi', 'E', 'I']}
RESERVED = {'mu', 'c', 'Y', 'S', 'T', 'xi'}            # ký hiệu nội bộ của tanh_method
ALLOWED = re.compile(r'^[A-Za-z0-9_\s+\-*/^().,=]*$')
TRANSFORMS = standard_transformations + (implicit_multiplication, convert_xor)


def _check_text(text):
    if not ALLOWED.match(text) or '__' in text or re.search(r'\.\s*[A-Za-z_]', text):
        raise ValueError('Ký tự không hợp lệ. Chỉ dùng chữ, số, + - * / ^ ( ) , = '
                         'và đạo hàm dạng u_x, u_xx, u_t ...')


def _names(text):
    return set(re.findall(r'[A-Za-z_]\w*', text))


def parse_pde(text):
    """Chuỗi như 'u_t + 6*u*u_x + u_xxx' -> biểu thức sympy theo u(x,t)."""
    text = (text or '').strip()
    if not text:
        raise ValueError('Chưa nhập PDE.')
    _check_text(text)
    if text.count('=') > 1:
        raise ValueError('Chỉ được có tối đa một dấu "=".')
    if '=' in text:
        lhs, rhs = text.split('=')
        if not lhs.strip() or not rhs.strip():
            raise ValueError('Thiếu một vế của dấu "=".')
        text = f'({lhs}) - ({rhs})'
    text = re.sub(r'\bu_([xt]+)\b',
                  lambda m: 'Derivative(u, ' + ', '.join(m.group(1)) + ')', text)
    bad_deriv = re.findall(r'\bu_\w+', text)
    if bad_deriv:
        raise ValueError(f'Đạo hàm không hợp lệ: {bad_deriv[0]} (chỉ dùng x, t, vd. u_xxt).')

    params = _names(text) - set(FUNCS) - {'u', 'x', 't', 'Derivative'}
    clash = sorted(n for n in params if n in RESERVED or re.fullmatch(r'[ab]\d+', n))
    if clash:
        raise ValueError(f'Tên "{clash[0]}" trùng ký hiệu nội bộ (mu, c, a0, a1, b1, ...). '
                         'Hãy đổi tên tham số.')
    local = {'u': U, 'x': tm.x, 't': tm.t, 'Derivative': sp.Derivative, **FUNCS}
    local.update({n: sp.Symbol(n, positive=True) for n in params})
    try:
        expr = parse_expr(text, local_dict=local, transformations=TRANSFORMS)
    except Exception as e:
        raise ValueError(f'Không phân tích được biểu thức: {e}')
    expr = sp.expand(expr)
    if not expr.has(U):
        raise ValueError('PDE phải chứa ẩn hàm u.')
    if any(f != U and f.has(U) for f in expr.atoms(sp.Function)):
        raise ValueError('Phương pháp tanh chỉ áp dụng khi PDE là đa thức theo u và các '
                         'đạo hàm của u (không có sin(u), exp(u), ...).')
    return expr, sorted((s for s in expr.free_symbols if s not in (tm.x, tm.t)), key=str)


def parse_plain(text):
    """Đọc lại một nghiệm dạng str(sympy) để vẽ đồ thị."""
    _check_text(text)
    local = {'x': tm.x, 't': tm.t, **FUNCS}
    local.update({n: sp.Symbol(n) for n in _names(text) - set(local)})
    return parse_expr(text, local_dict=local, transformations=standard_transformations)


def disp_latex(expr):
    """LaTeX gọn: u_{xx} thay cho đạo hàm riêng đầy đủ."""
    reps = {d: sp.Symbol('u_{' + ''.join(str(v) * n for v, n in d.variable_count) + '}')
            for d in expr.atoms(sp.Derivative)}
    return sp.latex(expr.xreplace(reps).xreplace({U: sp.Symbol('u')}))


def pde_latex(pde):
    return disp_latex(pde) + ' = 0'


def parse_info(req):
    pde, params = parse_pde(req.get('pde'))
    order = max((tm._deriv_order(d) for d in pde.atoms(sp.Derivative)), default=0)
    return {'latex': pde_latex(pde), 'params': [str(p) for p in params], 'order': int(order),
            'balance': [str(m) for m in tm.balance(pde, U)],
            'balance_sech': [str(m) for m in tm.balance_sech(pde, U)]}


#  giải (tiến trình con)
def solve(req):
    pde, params = parse_pde(req.get('pde'))
    method = req.get('method', 'tanh')
    if method not in ('tanh', 'coth', 'sech'):
        raise ValueError('Phương pháp không hợp lệ.')
    M = req.get('M')
    M = int(M) if M not in (None, '') else None
    if M is not None and not 1 <= M <= 8:
        raise ValueError('M phải trong khoảng 1..8.')
    want = {n.strip() for n in re.split(r'[,\s]+', req.get('solve_for') or '') if n.strip()}
    unknown = want - {str(p) for p in params}
    if unknown:
        raise ValueError(f'Tham số "{sorted(unknown)[0]}" không có trong PDE.')
    solve_for = [p for p in params if str(p) in want]

    t0 = time.time()
    out = {'pde_latex': pde_latex(pde), 'method': method, 'steps': [], 'solutions': [],
           'error': None, 'time_solve': None}
    try:
        Steps(pde, params, method, M, solve_for, req.get('verify', True), out).run()
    except ValueError as e:
        out['error'] = str(e)                          # vẫn trả về các bước đã làm được
    out['time_total'] = round(time.time() - t0, 2)
    return out

LIMIT = 6000                                           # ký tự LaTeX tối đa của một công thức


def P(v):
    return {'t': 'p', 'v': v}


def MATH(v):
    return {'t': 'math', 'v': v} if len(v) <= LIMIT else P(
        f'(Biểu thức quá dài để hiển thị: {len(v)} ký tự LaTeX.)')


def EQS(vs):
    return {'t': 'eqs', 'v': [v if len(v) <= LIMIT else
                              rf'\text{{(quá dài: {len(v)} ký tự)}}' for v in vs]}


def TABLE(head, rows):
    return {'t': 'table', 'head': head, 'rows': rows}


def _dname(n):
    return ['U', "U'", "U''", "U'''"][n] if n < 4 else f'U^{{({n})}}'


def _counts(d):
    return (sum(n for v, n in d.variable_count if v == tm.x),
            sum(n for v, n in d.variable_count if v == tm.t))


def _coef_latex(co, var):
    """Hệ số dạng q(var) * (1 - var^2)^k, vd. -2Y(1 - Y^2) thay cho 2Y(Y-1)(Y+1)."""
    co, k, base = sp.expand(co), 0, 1 - var**2
    while co != 0:
        q, r = sp.div(co, base, var)
        if r != 0:
            break
        co, k = q, k + 1
    q = sp.factor(co)
    if k == 0:
        return '' if q == 1 else '-' if q == -1 else (
            rf'\left({sp.latex(q)}\right)' if q.is_Add else sp.latex(q))
    b = rf'\left(1 - {sp.latex(var)}^{{2}}\right)' + (f'^{{{k}}}' if k > 1 else '')
    if q == 1:
        return b
    if q == -1:
        return '-' + b
    return (rf'\left({sp.latex(q)}\right)' if q.is_Add else sp.latex(q)) + ' ' + b


def _pow(var, k):
    return '' if k == 0 else var if k == 1 else f'{var}^{{{k}}}'


def _cond_latex(s):
    return ',\\; '.join(f'{sp.latex(k)} = {sp.latex(v)}' for k, v in s.items())


class Steps:
    def __init__(self, pde, params, method, M, solve_for, verify, out):
        self.pde, self.params, self.method, self.M = pde, params, method, M
        self.solve_for, self.verify, self.out = solve_for, verify, out
        self.sech, self.coth = method == 'sech', method == 'coth'
        self.order = max((tm._deriv_order(d) for d in pde.atoms(sp.Derivative)), default=0)

    def step(self, title, blocks, open_=True):
        self.out['steps'].append({'title': title, 'blocks': blocks, 'open': open_})

    def run(self):
        self.s_equation()
        self.s_travelling()
        self.s_sech_change() if self.sech else self.s_tanh_change()
        M = self.s_balance()
        U_ans, unknowns, basis = self.s_ansatz(M)
        eqs = self.s_substitute(U_ans, M)
        self.s_system(eqs, unknowns)
        sols = self.s_solve(eqs, unknowns)
        kept = self.s_filter(sols, U_ans, basis)
        self.s_result(kept)

    # 1
    def s_equation(self):
        b = [P('Xét phương trình đạo hàm riêng:'), MATH(pde_latex(self.pde))]
        if self.params:
            b.append(P('Tham số (coi là hằng số dương): '
                       + ', '.join(f'${sp.latex(p)}$' for p in self.params) + '.'))
        if self.solve_for:
            b.append(P('Các tham số được giải cùng như ẩn: '
                       + ', '.join(f'${sp.latex(p)}$' for p in self.solve_for) + '.'))
        name = {'tanh': 'tanh', 'coth': 'tanh–coth', 'sech': 'sech'}[self.method]
        b.append(P(f'Phương pháp: **{name}**. Cấp đạo hàm cao nhất: {self.order}.'))
        self.step('Phương trình', b)

    # 2
    def s_travelling(self):
        reps = {}
        for d in self.pde.atoms(sp.Derivative):
            nx, nt = _counts(d)
            reps[d] = tm.mu**(nx + nt) * (-tm.c)**nt * sp.Symbol(_dname(nx + nt))
        ode = sp.expand(self.pde.xreplace(reps).xreplace({U: sp.Symbol('U')}))
        self.step('Đổi biến sóng chạy', [
            P(r'Tìm nghiệm dạng sóng chạy $u(x,t) = U(\xi)$ với $\xi = \mu(x - c\,t)$, '
              r'trong đó $\mu$ (số sóng) và $c$ (vận tốc) là các hằng số chưa biết. Khi đó'),
            MATH(r'\frac{\partial}{\partial x} = \mu\,\frac{d}{d\xi}, \qquad '
                 r'\frac{\partial}{\partial t} = -c\,\mu\,\frac{d}{d\xi}.'),
            P(r'PDE trở thành phương trình vi phân thường theo $\xi$ '
              r"(dấu phẩy là đạo hàm theo $\xi$):"),
            MATH(sp.latex(ode) + ' = 0'),
        ])

    # 3a
    def s_tanh_change(self):
        Y = tm.Y
        V = sp.Function('U')(Y)
        rows, e = [], V
        for n in range(1, self.order + 1):
            e = sp.expand((1 - Y**2) * sp.diff(e, Y))
            rows.append(f'{_dname(n)} = ' + self._collect_derivs(e, V, Y))
        b = [P(r'Đặt $Y = \tanh\xi$. Vì $\dfrac{dY}{d\xi} = 1 - Y^2$ nên '
               r'$\dfrac{d}{d\xi} = (1 - Y^2)\dfrac{d}{dY}$. Các đạo hàm của $U$:'),
             EQS(rows),
             P('Nếu $U$ là đa thức theo $Y$ thì mọi đạo hàm của nó cũng là đa thức theo $Y$, '
               'nên phương trình vi phân trở thành một đẳng thức giữa các đa thức theo $Y$.')]
        if self.coth:
            b.append(P(r'Với tanh–coth, $U$ còn chứa các lũy thừa âm $Y^{-i}$ '
                       r'(tức $\coth^i\xi$); nhân thêm một lũy thừa của $Y$ để khử mẫu.'))
        self.step(r'Đổi biến $Y = \tanh\xi$', b)

    # 3b
    def s_sech_change(self):
        S, T = tm.S, sp.Symbol('T')
        V = sp.Function('U')(S)
        rows, pq = [], (V, sp.Integer(0))
        for n in range(1, self.order + 1):
            pq = tm._Dsech(pq)
            rows.append(f'{_dname(n)} = ' + self._collect_derivs(pq[0], V, S)
                        + (r' + T\left(' + self._collect_derivs(pq[1], V, S) + r'\right)'
                           if pq[1] != 0 else ''))
            rows[-1] = rows[-1].replace(r'= 0 + ', '= ')
        self.step(r'Đổi biến $S = \operatorname{sech}\xi$', [
            P(r"Đặt $S = \operatorname{sech}\xi$ và $T = \tanh\xi$. Khi đó "
              r"$S' = -S\,T$, $T' = S^2$ và $T^2 = 1 - S^2$. Các đạo hàm của $U(S)$:"),
            EQS(rows),
            P(r'Đạo hàm cấp lẻ có thừa số $T$. Sau khi thay $T^2 = 1 - S^2$, phương trình có dạng '
              r'$p(S) + T\,q(S) = 0$; vì $T$ không phải hàm hữu tỉ của $S$ nên phải có '
              r'$p(S) \equiv 0$ và $q(S) \equiv 0$.'),
        ])

    @staticmethod
    def _collect_derivs(e, V, var):
        if e == 0:
            return '0'
        ds = sorted(e.atoms(sp.Derivative), key=lambda d: -tm._deriv_order(d))
        parts = []
        for d in ds:
            k = tm._deriv_order(d)
            parts.append(_coef_latex(e.coeff(d), var) + ' U_{' + sp.latex(var) * k + '}')
        rest = sp.expand(e - sum(e.coeff(d) * d for d in ds))
        if rest != 0:
            parts.append(sp.latex(rest).replace(r'U{\left(' + sp.latex(var) + r' \right)}', 'U'))
        return ' + '.join(parts).replace('+ -', '- ')

    # 4
    def s_balance(self):
        Ms = sp.Symbol('M')
        degs = []
        for term in sp.Add.make_args(sp.expand(self.pde)):
            a = b = 0
            for f in sp.Mul.make_args(term):
                base, p = f.as_base_exp()
                if base == U:
                    a += p
                elif isinstance(base, sp.Derivative) and base.expr == U:
                    n = tm._deriv_order(base)
                    a += p
                    b += p * (2 * ((n + 1) // 2) if self.sech else n)
            if a > 0:
                degs.append((a, b, term))
        var = 'S' if self.sech else 'Y'
        if self.sech:
            rule = (r'Giả sử $U$ là đa thức bậc $M$ theo $S$. Đạo hàm cấp $n$ làm bậc theo $S$ '
                    r'tăng thêm $2\lceil n/2 \rceil$ (cấp lẻ chỉ thêm thừa số $T$).')
        else:
            rule = (r'Giả sử $U$ là đa thức bậc $M$ theo $Y$. Mỗi lần lấy đạo hàm, bậc tăng thêm 1, '
                    r'nên $U^{(n)}$ có bậc $M + n$.')
        rows = [[f'${disp_latex(term)}$', str(a), str(b), f'${sp.latex(a * Ms + b)}$']
                for a, b, term in degs]
        blocks = [P(rule), TABLE(['Số hạng', 'Bậc theo u', 'Đóng góp đạo hàm',
                                  f'Bậc cao nhất theo {var}'], rows)]

        if self.M is not None:
            blocks.append(P(f'Dùng $M = {self.M}$ (nhập thủ công).'))
            self.step('Cân bằng bậc M', blocks)
            return self.M

        lin = sorted({(a, b) for a, b, _ in degs})
        found = {}
        for (a1, b1), (a2, b2) in itertools.combinations(lin, 2):
            if a1 == a2:
                continue
            M = sp.Rational(b2 - b1, a1 - a2)
            if M <= 0:
                continue
            if a1 * M + b1 == max(a * M + b for a, b in lin):
                found.setdefault(M, (a1, b1, a2, b2))
        if found:
            blocks.append(P('Bậc cao nhất của hai số hạng phải bằng nhau (và lớn nhất) '
                            'để chúng triệt tiêu được nhau:'))
            blocks.append(EQS([rf'{sp.latex(a1 * Ms + b1)} = {sp.latex(a2 * Ms + b2)}'
                               rf' \;\Rightarrow\; M = {sp.latex(M)}'
                               for M, (a1, b1, a2, b2) in sorted(found.items())]))
        ints = [m for m in sorted(found) if m.is_integer]
        if not found:
            blocks.append(P('Không có cặp số hạng nào cân bằng được.'))
            self.step('Cân bằng bậc M', blocks)
            raise ValueError('Không cân bằng được bậc M (PDE tuyến tính, hoặc không có cặp số '
                             'hạng cân bằng). Hãy thử nhập M thủ công.')
        if not ints:
            blocks.append(P(f'$M = {sp.latex(sorted(found)[0])}$ không nguyên: cần đổi biến '
                            r'$u = v^{1/M}$ để đưa về bậc nguyên trước khi áp dụng phương pháp.'))
            self.step('Cân bằng bậc M', blocks)
            raise ValueError(f'M không nguyên {[str(m) for m in sorted(found)]}: '
                             'cần đổi biến u = v^(1/M) trước.')
        M = int(ints[0])
        blocks.append(P(f'Chọn $M = {M}$.'))
        self.step('Cân bằng bậc M', blocks)
        return M

    # 5
    def s_ansatz(self, M):
        if self.sech:
            a = sp.symbols(f'a0:{M + 1}')
            U_ans = sum(a[i] * tm.S**i for i in range(M + 1))
            b, basis, desc = (), tm.S, r'đa thức bậc $M$ theo $S = \operatorname{sech}\xi$'
        else:
            a = sp.symbols(f'a0:{M + 1}')
            b = sp.symbols(f'b1:{M + 1}') if self.coth else ()
            U_ans = sum(a[i] * tm.Y**i for i in range(M + 1))
            if self.coth:
                U_ans += sum(b[i - 1] * tm.Y**(-i) for i in range(1, M + 1))
            basis = tm.Y
            desc = (r'tổng các lũy thừa $Y^{-M}, \dots, Y^{M}$ ($\tanh$ và $\coth$)' if self.coth
                    else r'đa thức bậc $M$ theo $Y = \tanh\xi$')
        unknowns = list(a) + list(b) + [tm.mu, tm.c] + list(self.solve_for)
        disp = ' + '.join(sp.latex(term) for term in
                          [a[i] * basis**i for i in range(M + 1)]
                          + [b[i - 1] / basis**i for i in range(1, len(b) + 1)])
        self.step('Dạng nghiệm (ansatz)', [
            P(f'Tìm $U$ dưới dạng {desc}:'),
            MATH('U = ' + disp),
            P(f'Ẩn cần tìm ({len(unknowns)}): ' + ', '.join(f'${sp.latex(v)}$' for v in unknowns)
              + '.'),
        ])
        return U_ans, unknowns, basis

    # 6
    def s_substitute(self, U_ans, M):
        if self.sech:
            p, q = tm.reduce_to_S(self.pde, U, U_ans)
            self.step('Thế vào phương trình', [
                P(r'Thế ansatz vào phương trình, rút gọn $T^2 = 1 - S^2$, được $p(S) + T\,q(S) = 0$ với:'),
                MATH('p(S) = ' + self._poly_latex(sp.Poly(p, tm.S), 'S')),
                MATH('q(S) = ' + self._poly_latex(sp.Poly(q, tm.S), 'S')),
            ], open_=False)
            return ([(_pow('S', k) or '1', e) for (k,), e in sp.Poly(p, tm.S).terms() if e != 0]
                    + [(('T ' + _pow('S', k)).strip(), e)
                       for (k,), e in sp.Poly(q, tm.S).terms() if e != 0])

        expr = tm.reduce_to_Y(self.pde, U, U_ans)
        note = ''
        if self.coth:
            expr = sp.expand(expr * tm.Y**(4 * M + 4))
            note = f' Nhân hai vế với $Y^{{{4 * M + 4}}}$ để khử các lũy thừa âm.'
        poly = sp.Poly(sp.numer(sp.together(expr)), tm.Y)
        self.step('Thế vào phương trình', [
            P('Thế ansatz và các công thức đạo hàm vào phương trình vi phân.' + note
              + f' Được một đa thức bậc {poly.degree()} theo $Y$:'),
            MATH(self._poly_latex(poly, 'Y') + ' = 0'),
        ], open_=False)
        return [(_pow('Y', k) or '1', e) for (k,), e in poly.terms() if e != 0]

    @staticmethod
    def _poly_latex(poly, var):
        if poly.is_zero:
            return '0'
        return ' + '.join(rf'\left({sp.latex(co)}\right) {_pow(var, k)}'.rstrip()
                          for (k,), co in poly.terms())

    # 7
    def s_system(self, eqs, unknowns):
        self.step('Hệ phương trình đại số', [
            P('Đa thức bằng 0 với mọi $\\xi$ nên mọi hệ số phải bằng 0. '
              f'Được {len(eqs)} phương trình, {len(unknowns)} ẩn:'),
            EQS([rf'[{k}]\quad {sp.latex(e)} = 0' for k, e in eqs]),
        ])

    # 8
    def s_solve(self, eqs, unknowns):
        t0 = time.time()
        sols = sp.solve([e for _, e in eqs], unknowns, dict=True)
        self.out['time_solve'] = round(time.time() - t0, 2)
        self._raw = sols
        return sols

    # 9
    def s_filter(self, sols, U_ans, basis):
        xi = tm.mu * (tm.x - tm.c * tm.t)
        f = sp.sech if self.sech else sp.tanh
        zero = {basis: 1} if self.coth else {basis: 0}
        kept, rows = [], []
        for i, s in enumerate(sols, 1):
            reason = None
            if s.get(tm.mu, tm.mu) == 0:
                reason = r'loại: $\mu = 0$ (suy biến)'
            elif any(v.has(sp.I) for v in s.values()):
                reason = 'loại: nghiệm phức'
            else:
                Us = U_ans.subs(s)
                if sp.simplify(Us - Us.subs(zero)) == 0:
                    reason = 'loại: nghiệm hằng'
                else:
                    sol = sp.simplify(Us.subs(basis, f(xi.subs(s))))
                    dup = next((j for j, (_, old) in enumerate(kept, 1)
                                if tm.same_solution(sol, old)), None)
                    if dup:
                        reason = f'loại: trùng nghiệm {dup}'
                    else:
                        kept.append((s, sol))
                        reason = f'**giữ → nghiệm {len(kept)}**'
            rows.append([str(i), f'${_cond_latex(s)}$', reason])
        self.step('Giải hệ và lọc nghiệm', [
            P(f'Tìm được {len(sols)} bộ nghiệm ({self.out["time_solve"]} s). '
              r'Loại bỏ các bộ cho $\mu = 0$, nghiệm phức, nghiệm hằng và các bộ cho cùng một '
              r'hàm $u$ (ví dụ $(\mu, a_1) \to (-\mu, -a_1)$).'),
            P(self._tally(rows, len(kept))),
            TABLE(['#', 'Bộ nghiệm', 'Kết quả'], rows) if rows else P('Hệ vô nghiệm.'),
        ])
        return kept

    @staticmethod
    def _tally(rows, n_kept):
        cnt = {}
        for r in rows:
            if r[2].startswith('loại'):
                key = 'trùng nghiệm khác' if 'trùng' in r[2] else r[2][len('loại: '):]
                cnt[key] = cnt.get(key, 0) + 1
        parts = [f'{v} bộ {k}' for k, v in cnt.items()]
        return (f'Tổng kết: **giữ {n_kept}** bộ' + ('; loại ' + ', '.join(parts) if parts else '')
                + '.')

    # 10
    def s_result(self, kept):
        back = (r'S = \operatorname{sech}\big(\mu(x - c\,t)\big)' if self.sech
                else r'Y = \tanh\big(\mu(x - c\,t)\big)')
        if not kept:
            self.step('Nghiệm', [P('Không có nghiệm sóng chạy dạng này. Thử phương pháp khác '
                                   'hoặc chọn M khác.')])
            return
        blocks = [P(f'Thay ngược ${back}$ cùng các giá trị tìm được:'),
                  EQS([rf'u_{{{i}}}(x,t) = {sp.latex(sol)}' for i, (_, sol) in enumerate(kept, 1)])]
        rows = []
        for i, (cond, sol) in enumerate(kept, 1):
            ok = tm.verify(self.pde, U, sol, cond) if self.verify else None
            self.out['solutions'].append({
                'latex': sp.latex(sol), 'text': str(sol), 'verified': ok,
                'cond': [f'{sp.latex(k)} = {sp.latex(v)}' for k, v in cond.items()],
                'symbols': sorted(str(s) for s in sol.free_symbols if s not in (tm.x, tm.t)),
            })
            rows.append([f'$u_{{{i}}}$', '✓ thỏa PDE' if ok else '✗ chưa rút gọn được về 0'])
        if self.verify:
            blocks += [P('Kiểm chứng: thế từng nghiệm vào PDE ban đầu và rút gọn vế trái.'),
                       TABLE(['Nghiệm', 'Vế trái sau rút gọn = 0?'], rows)]
        self.step('Nghiệm', blocks)


def _worker(req, q):
    try:
        q.put(('ok', solve(req)))
    except ValueError as e:
        q.put(('err', str(e)))
    except Exception as e:
        q.put(('err', f'{type(e).__name__}: {e}'))


METHOD_NAMES = {'tanh': 'tanh', 'sech': 'sech', 'coth': 'tanh–coth'}
AUTO_ORDER = ['tanh', 'sech', 'coth']                  # từ nhanh đến chậm


def _run_one(req, timeout):
    """Chạy solve(req) trong tiến trình con -> ('ok', data) | ('err', msg) | ('timeout', None)."""
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(req, q), daemon=True)
    p.start()
    try:
        return q.get(timeout=timeout)
    except queue.Empty:
        p.terminate()
        return 'timeout', None
    finally:
        p.join(2)


def run_solve(req):
    parse_pde(req.get('pde'))                          # báo lỗi cú pháp ngay, không cần tiến trình con
    timeout = min(max(float(req.get('timeout') or 60), 5), 600)
    if req.get('method') == 'auto':
        return run_auto(req, timeout)
    status, data = _run_one(req, timeout)
    if status == 'timeout':
        raise ValueError(f'Quá thời gian {timeout:g}s: hệ phương trình quá lớn để sympy giải. '
                         'Thử tăng giới hạn thời gian, giảm M hoặc bớt tham số cần giải.')
    if status == 'err':
        raise ValueError(data)
    return data


def _signature(expr, points):
    """Giá trị của nghiệm tại vài điểm ngẫu nhiên (x, t và tham số), để so sánh nhanh."""
    syms = sorted(expr.free_symbols, key=str)
    f = sp.lambdify(syms, expr, modules='numpy')
    with np.errstate(all='ignore'):
        return np.array([complex(f(*[pt[str(s)] for s in syms])) for pt in points])


def mark_duplicates(runs):
    items = [(run['method'], i, s, parse_plain(s['text']))
             for run in runs if run['data'] for i, s in enumerate(run['data']['solutions'])]
    names = sorted({str(v) for *_, e in items for v in e.free_symbols})
    rng = np.random.default_rng(12345)
    points = [{n: complex(rng.uniform(-1.5, 1.5) if n in ('x', 't') else rng.uniform(0.3, 1.3))
               for n in names} for _ in range(5)]
    sigs = []
    for *_, e in items:
        try:
            sigs.append(_signature(e, points))
        except Exception:
            sigs.append(None)
    for k, (m, i, s, _) in enumerate(items):
        s['same_as'] = []
        for j, (m2, i2, _, _) in enumerate(items):
            a, b = sigs[k], sigs[j]
            if m2 == m or a is None or b is None or not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            if np.all(np.abs(a - b) <= 1e-8 * (1 + np.abs(a))):
                s['same_as'].append({'method': m2, 'name': METHOD_NAMES[m2], 'index': i2 + 1})

    # thêm một đoạn so sánh vào bước "Nghiệm" của mỗi phương pháp
    for run in runs:
        d = run['data']
        if not d or not d['solutions']:
            continue
        lines = []
        for i, s in enumerate(d['solutions'], 1):
            if s['same_as']:
                refs = ', '.join(f'nghiệm {r["index"]} của **{r["name"]}**' for r in s['same_as'])
                lines.append(f'$u_{{{i}}}$ trùng {refs}.')
            else:
                lines.append(f'$u_{{{i}}}$ **chỉ phương pháp này tìm ra**.')
        step = next((st for st in d['steps'] if st['title'] == 'Nghiệm'), None)
        if step:
            step['blocks'].append(P('So sánh với các phương pháp khác:'))
            step['blocks'] += [P('• ' + ln) for ln in lines]


def run_auto(req, timeout):
    """Chạy song song cả ba phương pháp, mỗi phương pháp một tiến trình, chung một hạn chót."""
    pde, _ = parse_pde(req.get('pde'))
    ctx = mp.get_context('spawn')
    t0 = time.time()
    jobs = []
    for m in AUTO_ORDER:
        q = ctx.Queue()
        p = ctx.Process(target=_worker, args=({**req, 'method': m}, q), daemon=True)
        p.start()
        jobs.append((m, p, q))
    deadline = t0 + timeout
    runs = []
    for m, p, q in jobs:
        try:
            status, data = q.get(timeout=max(0.1, deadline - time.time()))
        except queue.Empty:
            p.terminate()
            status, data = 'timeout', None
        finally:
            p.join(2)
        if status == 'err':                            # lỗi đầu vào: giống nhau ở mọi phương pháp
            for _, other, _ in jobs:
                other.terminate()
            raise ValueError(data)
        runs.append({'method': m, 'name': METHOD_NAMES[m], 'status': status, 'data': data,
                     'timeout': timeout})
    mark_duplicates(runs)
    best = next((r['method'] for r in runs if r['data'] and r['data']['solutions']),
                AUTO_ORDER[0])
    return {'auto': True, 'pde_latex': pde_latex(pde), 'runs': runs, 'default': best,
            'time_total': round(time.time() - t0, 2)}


#  đồ thị
def _num(v, default, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return min(max(v, lo), hi) if np.isfinite(v) else default


def _speed(expr):
    """Vận tốc sóng v = -u_t/u_x (hằng số với nghiệm sóng chạy), lấy trung vị tại vài điểm."""
    try:
        ux, ut = sp.diff(expr, tm.x), sp.diff(expr, tm.t)
        fx = sp.lambdify((tm.x, tm.t), ux, modules='numpy')
        ft = sp.lambdify((tm.x, tm.t), ut, modules='numpy')
        vs = []
        with np.errstate(all='ignore'):
            for xv in (-1.3, -0.45, 0.35, 0.8, 1.7):
                a, b = complex(fx(xv, 0.1)), complex(ft(xv, 0.1))
                if abs(a) > 1e-10:
                    v = -b / a
                    if np.isfinite(v) and abs(v.imag) < 1e-7 * (1 + abs(v.real)):
                        vs.append(v.real)
        return round(float(np.median(vs)), 6) if vs else None
    except Exception:
        return None


def make_plot(req):
    """Bảng giá trị u(x, t) để vẽ. Tùy chọn: x0, x1 (khoảng x khi zoom), sets (nhiều bộ tham số)."""
    base = parse_plain(req.get('expr', ''))
    L = _num(req.get('L'), 15, 1, 500)
    T = _num(req.get('T'), 4, 0, 500)
    x0 = _num(req.get('x0'), -L, -1e4, 1e4)
    x1 = _num(req.get('x1'), L, -1e4, 1e4)
    if not x1 > x0:
        x0, x1 = -L, L
    nx = int(_num(req.get('nx'), 401, 50, 1201))
    nt = int(_num(req.get('nt'), 41, 2, 121))
    sets = req.get('sets') or [req.get('values') or {}]
    if not isinstance(sets, list):
        raise ValueError('sets phải là danh sách')
    X = np.linspace(x0, x1, nx)
    ts = np.linspace(0, T, nt)
    series = []
    for values in sets[:5]:
        syms = base.free_symbols - {tm.x, tm.t}
        expr = base.subs({s: _num(values.get(s.name), 1.0, -1e6, 1e6) for s in syms})
        f = sp.lambdify((tm.x, tm.t), expr, modules='numpy')
        frames = []
        with np.errstate(all='ignore'):
            for tv in ts:
                y = np.broadcast_to(np.asarray(f(X.astype(complex), complex(tv)), dtype=complex),
                                    X.shape)
                real = np.abs(y.imag) <= 1e-9 * (1 + np.abs(y.real))
                yr = np.where(real & np.isfinite(y.real) & (np.abs(y.real) < 1e8), y.real, np.nan)
                frames.append([None if np.isnan(v) else round(float(v), 6) for v in yr])
        series.append({'values': values, 'frames': frames, 'speed': _speed(expr)})
    return {'x': [round(float(v), 6) for v in X], 't': [round(float(v), 4) for v in ts],
            'frames': series[0]['frames'], 'speed': series[0]['speed'], 'series': series}


#  HTTP
CTYPES = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css'}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype='application/json'):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/examples':
            return self._send(200, PRESETS)
        name = 'index.html' if path in ('/', '/index.html') else (
            os.path.basename(path) if path.startswith('/static/') else None)
        fp = os.path.join(STATIC, name) if name else None
        if fp and os.path.splitext(name)[1] in CTYPES and os.path.isfile(fp):
            with open(fp, 'rb') as f:
                return self._send(200, f.read(), CTYPES[os.path.splitext(name)[1]])
        self._send(404, {'error': 'Không tìm thấy'})

    def do_POST(self):
        routes = {'/api/parse': parse_info, '/api/solve': run_solve, '/api/plot': make_plot}
        fn = routes.get(self.path.split('?')[0])
        if not fn:
            return self._send(404, {'error': 'Không tìm thấy'})
        try:
            n = int(self.headers.get('Content-Length') or 0)
            req = json.loads(self.rfile.read(n) or b'{}')
            self._send(200, fn(req))
        except ValueError as e:
            self._send(400, {'error': str(e)})
        except Exception as e:
            self._send(500, {'error': f'{type(e).__name__}: {e}'})


def main():
    ap = argparse.ArgumentParser(description='Web local cho phương pháp tanh')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://127.0.0.1:{args.port}'
    print(f'Đang chạy tại {url}  (Ctrl+C để dừng)')
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nĐã dừng.')


if __name__ == '__main__':
    main()
