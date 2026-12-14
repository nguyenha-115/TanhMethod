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
RESERVED = {'c1', 'c2', 'Delta', 'T', 'S', 'xi'}   # ký hiệu nội bộ của tanh_method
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
    clash = sorted(n for n in params if n in RESERVED or re.fullmatch(r'a\d+', n))
    if clash:
        raise ValueError(f'Tên "{clash[0]}" trùng ký hiệu nội bộ (c1, c2, Delta, a0, a1, ...). '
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


def disp_latex(expr, fn=U, name='u'):
    """LaTeX gọn: u_{xx} thay cho đạo hàm riêng đầy đủ."""
    reps = {d: sp.Symbol(name + '_{' + ''.join(str(v) * n for v, n in d.variable_count) + '}')
            for d in expr.atoms(sp.Derivative) if d.expr == fn}
    return sp.latex(expr.xreplace(reps).xreplace({fn: sp.Symbol(name)}))


def pde_latex(pde, fn=U, name='u'):
    return disp_latex(pde, fn, name) + ' = 0'


def power_change(pde, k, fn):
    """Đổi biến u = fn^k (k = M không nguyên, khi đó fn có bậc 1). Trả về (PDE đa thức theo fn,
    thừa số đã nhân vào hai vế), hoặc None nếu không khử được hết lũy thừa phân số."""
    e = sp.expand(pde.subs(U, fn**k).doit())
    exps = [sum((p for b, p in (f.as_base_exp() for f in sp.Mul.make_args(term)) if b == fn),
                sp.Integer(0))
            for term in sp.Add.make_args(e)]
    lo = min(exps)
    if any(not (p - lo).is_integer for p in exps):
        return None
    c, new = sp.expand(e * fn**(-lo)).as_content_primitive()
    return sp.expand(new), fn**(-lo) / c


def parse_info(req):
    pde, params = parse_pde(req.get('pde'))
    order = max((tm._deriv_order(d) for d in pde.atoms(sp.Derivative)), default=0)
    return {'latex': pde_latex(pde), 'params': [str(p) for p in params], 'order': int(order),
            'balance': [str(m) for m in tm.balance(pde, U)],
            'balance_sech': [str(m) for m in tm.balance_sech(pde, U)]}


def parse_M(text):
    """'' -> None (tự động); '2' -> 2; '2/3' hoặc '0.5' -> Rational (đổi biến u = v^M)."""
    text = str(text if text is not None else '').strip().replace(',', '.')
    if not text:
        return None
    m = re.fullmatch(r'(\d+)\s*/\s*(\d+)|\d+(\.\d+)?', text)
    if not m or (m.group(2) is not None and int(m.group(2)) == 0):
        raise ValueError('M phải là số nguyên hoặc phân số dương, vd. 2 hoặc 2/3.')
    M = sp.Rational(int(m.group(1)), int(m.group(2))) if m.group(1) else sp.Rational(text)
    if M.is_integer and not 1 <= M <= 8:
        raise ValueError('M nguyên phải trong khoảng 1..8.')
    if not M.is_integer and not (0 < M <= 8 and M.q <= 12):
        raise ValueError('M phân số phải trong khoảng (0, 8] với mẫu số không quá 12.')
    return int(M) if M.is_integer else M


#  giải (tiến trình con)
def solve(req):
    pde, params = parse_pde(req.get('pde'))
    method = req.get('method', 'tanh')
    if method not in ('tanh', 'sech'):
        raise ValueError('Phương pháp không hợp lệ.')
    M = parse_M(req.get('M'))
    want = {n.strip() for n in re.split(r'[,\s]+', req.get('solve_for') or '') if n.strip()}
    unknown = want - {str(p) for p in params}
    if unknown:
        raise ValueError(f'Tham số "{sorted(unknown)[0]}" không có trong PDE.')
    solve_for = [p for p in params if str(p) in want]
    solver = req.get('solver') or 'groebner'
    if solver not in ('groebner', 'solve'):
        raise ValueError('Cách giải hệ không hợp lệ.')

    t0 = time.time()
    out = {'pde_latex': pde_latex(pde), 'method': method, 'steps': [], 'solutions': [],
           'error': None, 'time_solve': None}
    try:
        Steps(pde, params, method, M, solve_for, req.get('verify', True), out, solver).run()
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
    """Hệ số dạng q(var) * (1 - var^2)^k, vd. -2T(1 - T^2) thay cho 2T(T-1)(T+1)."""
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
    """Lời giải viết liền mạch như một bài giải bình thường (không đánh số bước)."""

    def __init__(self, pde, params, method, M, solve_for, verify, out, solver='groebner'):
        self.pde, self.params, self.method, self.M = pde, params, method, M
        self.solver = solver
        self.solve_for, self.verify, self.out = solve_for, verify, out
        self.sech = method == 'sech'
        self.order = max((tm._deriv_order(d) for d in pde.atoms(sp.Derivative)), default=0)
        # ẩn hàm đang giải: u, hoặc v sau khi đổi biến u = v^k (khi M không nguyên)
        self.pde0, self.fn, self.fname, self.k = pde, U, 'u', None

    def add(self, key, blocks):
        self.out['steps'].append({'key': key, 'blocks': blocks})

    def _dl(self, expr):
        return disp_latex(expr, self.fn, self.fname)

    def run(self):
        self.s_power_change()
        self.s_travelling()
        self.s_sech_change() if self.sech else self.s_tanh_change()
        M = self.s_balance()
        U_ans, unknowns, basis = self.s_ansatz(M)
        eqs = self.s_substitute(U_ans, M)
        self.s_system(eqs)
        sols = self.s_solve(eqs, unknowns)
        kept, n_dup = self.s_filter(sols, U_ans, basis)
        self.s_result(kept, n_dup)

    # phương trình + sóng chạy
    def _intro(self):
        b = [P('Xét phương trình'), MATH(pde_latex(self.pde0))]
        if self.params:
            names = ', '.join(f'${sp.latex(p)}$' for p in self.params)
            b.append(P(f'với {names} là {"các hằng số dương" if len(self.params) > 1 else "hằng số dương"}'
                       + (', trong đó ' + ', '.join(f'${sp.latex(p)}$' for p in self.solve_for)
                          + ' chưa biết, cần tìm cùng các hệ số' if self.solve_for else '') + '.'))
        return b

    # đổi biến khi M không nguyên
    def s_power_change(self):
        forced = self.M is not None and not sp.Integer(self.M) == self.M   # M phân số nhập tay
        if forced:
            cands = [sp.Rational(self.M)]
            head = [P(f'Ta tìm nghiệm với bậc $M = {sp.latex(cands[0])}$ (nhập thủ công).')]
        else:
            if self.M is not None:
                return                                 # M nguyên nhập tay: giải trực tiếp theo u
            degs = self._degs()
            found = self._found(degs)
            if not found or any(m.is_integer for m in found):
                return
            cands = sorted(found)
            head = self._balance_blocks(degs, found)
        taken = {str(s) for s in self.pde.free_symbols}
        name = next(n for n in ('v', 'w', 'z', 'y', 'q') if n not in taken)
        fn = sp.Function(name)(tm.x, tm.t)
        for k in cands:
            res = power_change(self.pde, k, fn)
            if res:
                break
        else:
            if forced:
                self.add('power', self._intro() + head + [P(
                    f'Đổi biến $u = {name}^{{{sp.latex(cands[0])}}}$ không khử được hết các lũy thừa '
                    'phân số, nên không đưa được về phương trình đa thức.')])
                raise ValueError(f'Với M = {cands[0]}, đổi biến u = v^M không đưa được về phương '
                                 'trình đa thức. Thử M khác hoặc để trống để tự động.')
            return                                     # s_balance sẽ báo M không nguyên
        new, mult = res
        b = self._intro() + head
        b.append(P(f'Vì $M = {sp.latex(k)}$ không phải số nguyên nên $U$ không thể là đa thức theo '
                   f'${"S" if self.sech else "T"}$. Ta đổi biến $u = {name}^{{M}}$, tức là'))
        b.append(MATH(rf'u = {name}^{{{sp.latex(k)}}} \quad\Longleftrightarrow\quad '
                      rf'{name} = u^{{{sp.latex(1 / k)}}},'))
        b.append(P(f'khi đó ${name}$ có bậc ${sp.latex(1 / k)} \\cdot {sp.latex(k)} = 1$ nên có '
                   'thể tìm dưới dạng đa thức. Ta có'))
        rows = [f'{disp_latex(U)} = {disp_latex(fn**k, fn, name)}']
        rows += [f'{disp_latex(d)} = {disp_latex(sp.factor(d.subs(U, fn**k).doit()), fn, name)}'
                 for d in sorted(self.pde.atoms(sp.Derivative), key=tm._deriv_order)]
        b.append(EQS(rows))
        b.append(P(f'Thay vào phương trình rồi nhân hai vế với ${disp_latex(mult, fn, name)}$, '
                   f'ta được phương trình đa thức theo ${name}$ và các đạo hàm của nó:'))
        b.append(MATH(pde_latex(new, fn, name) + '.'))
        self.add('power', b)
        self.pde, self.fn, self.fname, self.k = new, fn, name, k
        self.order = max((tm._deriv_order(d) for d in new.atoms(sp.Derivative)), default=0)
        if forced:
            self.M = 1                                 # u = v^M nên v có bậc 1

    def s_travelling(self):
        b = [] if self.k else self._intro()
        reps, rows = {}, []
        for d in sorted(self.pde.atoms(sp.Derivative), key=tm._deriv_order):
            nx, nt = _counts(d)
            k = tm.c1**nx * tm.c2**nt
            reps[d] = k * sp.Symbol(_dname(nx + nt))
            rows.append(f'{self._dl(d)} = {sp.latex(k)}\\,{_dname(nx + nt)}')
        ode = sp.expand(self.pde.xreplace(reps).xreplace({self.fn: sp.Symbol('U')}))
        b += [
            P(rf'Tìm nghiệm sóng chạy dạng ${self.fname}(x,t) = U(\xi)$ với $\xi = c_1 x + c_2 t + \Delta$, '
              r'trong đó $c_1, c_2$ là các hằng số cần tìm và $\Delta$ là hằng số tùy ý. '
              r"Khi đó"),
            MATH(r',\qquad '.join(rows)),
            P('Thay vào phương trình ta được phương trình vi phân thường'),
            MATH(sp.latex(ode) + r' = 0. \tag{1}'),
        ]
        self.add('ode', b)

    def s_tanh_change(self):
        T = tm.T
        V = sp.Function('U')(T)
        rows, e = [], V
        for n in range(1, self.order + 1):
            e = sp.expand((1 - T**2) * sp.diff(e, T))
            rows.append(f'{_dname(n)} = ' + self._collect_derivs(e, V, T))
        self.add('change', [
            P(r'Đặt $T = \tanh\xi$. Vì $\dfrac{dT}{d\xi} = 1 - T^2$ nên '
              r'$\dfrac{d}{d\xi} = (1 - T^2)\dfrac{d}{dT}$, do đó'),
            EQS(rows),
        ])

    def s_sech_change(self):
        S = tm.S
        V = sp.Function('U')(S)
        rows, pq = [], (V, sp.Integer(0))
        for n in range(1, self.order + 1):
            pq = tm._Dsech(pq)
            rows.append(f'{_dname(n)} = ' + self._collect_derivs(pq[0], V, S)
                        + (r' + T\left(' + self._collect_derivs(pq[1], V, S) + r'\right)'
                           if pq[1] != 0 else ''))
            rows[-1] = rows[-1].replace(r'= 0 + ', '= ')
        self.add('change', [
            P(r"Đặt $S = \operatorname{sech}\xi$ và $T = \tanh\xi$. Ta có "
              r"$S' = -S\,T$, $T' = S^2$ và $T^2 = 1 - S^2$, do đó"),
            EQS(rows),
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

    # bậc M
    def _degs(self):
        """(a, b, số hạng): số hạng có bậc a*M + b theo T (hoặc S)."""
        degs = []
        for term in sp.Add.make_args(sp.expand(self.pde)):
            a = b = 0
            for f in sp.Mul.make_args(term):
                base, p = f.as_base_exp()
                if base == self.fn:
                    a += p
                elif isinstance(base, sp.Derivative) and base.expr == self.fn:
                    n = tm._deriv_order(base)
                    a += p
                    b += p * (2 * ((n + 1) // 2) if self.sech else n)
            if a > 0:
                degs.append((a, b, term))
        return degs

    @staticmethod
    def _found(degs):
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
        return found

    def _balance_blocks(self, degs, found):
        Ms = sp.Symbol('M')
        if self.sech:
            rule = (r'Giả sử $U$ là đa thức bậc $M$ theo $S$. Đạo hàm cấp $n$ làm bậc theo $S$ '
                    r'tăng thêm $2\lceil n/2 \rceil$ (đạo hàm cấp lẻ chỉ thêm thừa số $T$), nên ')
        else:
            rule = (r'Giả sử $U$ là đa thức bậc $M$ theo $T$. Mỗi lần lấy đạo hàm, bậc theo $T$ '
                    r'tăng thêm 1, nên ')
        rule += ', '.join(f'số hạng ${self._dl(term)}$ có bậc ${sp.latex(a * Ms + b)}$'
                          for a, b, term in degs) + '.'
        blocks = [P(rule)]
        if not found:
            return blocks
        blocks.append(P('Để các số hạng bậc cao nhất triệt tiêu được nhau, cho hai bậc cao nhất '
                        'bằng nhau:'))
        blocks.append(EQS([rf'{sp.latex(a1 * Ms + b1)} = {sp.latex(a2 * Ms + b2)}'
                           rf' \;\Rightarrow\; M = {sp.latex(M)}'
                           for M, (a1, b1, a2, b2) in sorted(found.items())]))
        return blocks

    def s_balance(self):
        var = 'S' if self.sech else 'T'
        if self.M is not None:
            self.add('balance', [P(f'Ta tìm $U$ dưới dạng đa thức bậc $M = {self.M}$ theo ${var}$.')])
            return self.M

        degs = self._degs()
        found = self._found(degs)
        blocks = self._balance_blocks(degs, found)
        if not found:
            blocks.append(P('Không có hai số hạng nào cân bằng được bậc cao nhất.'))
            self.add('balance', blocks)
            raise ValueError('Không cân bằng được bậc M (PDE tuyến tính, hoặc không có cặp số '
                             'hạng cân bằng). Hãy thử nhập M thủ công.')
        ints = [m for m in sorted(found) if m.is_integer]
        if not ints:
            blocks.append(P(f'$M = {sp.latex(sorted(found)[0])}$ không nguyên và phép đổi biến '
                            r'$u = v^{M}$ không đưa được phương trình về dạng đa thức, nên '
                            'không tìm được nghiệm dạng này.'))
            self.add('balance', blocks)
            raise ValueError(f'M không nguyên {[str(m) for m in sorted(found)]} và đổi biến '
                             'u = v^M không đưa được về phương trình đa thức.')
        M = int(ints[0])
        if len(found) > 1:
            blocks.append(P(f'Lấy $M = {M}$.'))
        self.add('balance', blocks)
        return M

    def s_ansatz(self, M):
        a = sp.symbols(f'a0:{M + 1}')
        basis = tm.S if self.sech else tm.T
        U_ans = sum(a[i] * basis**i for i in range(M + 1))
        unknowns = list(a) + [tm.c1, tm.c2] + list(self.solve_for)
        disp = ' + '.join(sp.latex(a[i] * basis**i) for i in range(M + 1))
        self.add('ansatz', [P('Vậy ta tìm $U$ dưới dạng'), MATH('U = ' + disp + '.')])
        return U_ans, unknowns, basis

    def s_substitute(self, U_ans, M):
        if self.sech:
            p, q = tm.reduce_to_S(self.pde, self.fn, U_ans)
            self.add('substitute', [
                P(r'Thay vào (1) và dùng $T^2 = 1 - S^2$, phương trình có dạng '
                  r'$p(S) + T\,q(S) = 0$ với'),
                MATH('p(S) = ' + self._poly_latex(sp.Poly(p, tm.S), 'S') + ','),
                MATH('q(S) = ' + self._poly_latex(sp.Poly(q, tm.S), 'S') + '.'),
                P(r'Vì $T$ không biểu diễn hữu tỉ được qua $S$ nên phải có $p(S) \equiv 0$ và '
                  r'$q(S) \equiv 0$.'),
            ])
            return ([e for e in sp.Poly(p, tm.S).coeffs() if e != 0]
                    + [e for e in sp.Poly(q, tm.S).coeffs() if e != 0])

        expr = tm.reduce_to_T(self.pde, self.fn, U_ans)
        poly = sp.Poly(sp.numer(sp.together(expr)), tm.T)
        self.add('substitute', [P('Thay vào (1), ta được'), MATH(self._poly_latex(poly, 'T') + ' = 0.')])
        return [e for e in poly.coeffs() if e != 0]

    @staticmethod
    def _poly_latex(poly, var):
        if poly.is_zero:
            return '0'
        return ' + '.join(rf'\left({sp.latex(co)}\right) {_pow(var, k)}'.rstrip()
                          for (k,), co in poly.terms())

    def s_system(self, eqs):
        var = 'S' if self.sech else 'T'
        body = r' \\ '.join(f'{sp.latex(e)} = 0' for e in eqs)
        sysm = r'\begin{cases} ' + body + r' \end{cases}'
        self.add('system', [
            P(f'Đồng nhất các hệ số của các lũy thừa của ${var}$ với $0$, ta được hệ'),
            MATH(sysm) if len(sysm) <= LIMIT else EQS([f'{sp.latex(e)} = 0' for e in eqs]),
        ])

    def s_solve(self, eqs, unknowns):
        t0 = time.time()
        if self.solver != 'groebner':
            sols = tm.solve_system(eqs, unknowns, 'solve')
            self.out['time_solve'] = round(time.time() - t0, 2)
            return sols
        G, gens, w = tm.groebner_basis(eqs, unknowns, c2_first=bool(self.k))
        order = ' > '.join(sp.latex(g) for g in gens)
        b = [P(r'Để giải hệ, ta dùng cơ sở Grobner. Vì nghiệm cần có $c_1 \neq 0$, thêm ẩn phụ '
               f'${sp.latex(w)}$ và phương trình $c_1 {sp.latex(w)} - 1 = 0$. '
               f'Với thứ tự từ điển ${order}$, cơ sở Grobner của hệ là')]
        exprs = list(G.exprs)
        if exprs == [1]:
            b += [MATH(r'G = \{1\}.'),
                  P(r'Vì $1 \in G$ nên hệ vô nghiệm khi $c_1 \neq 0$.')]
        else:
            body = r' \\ '.join(f'{sp.latex(g)} = 0' for g in exprs)
            sysm = r'\begin{cases} ' + body + r' \end{cases}'
            b += [MATH(sysm) if len(sysm) <= LIMIT else EQS([f'{sp.latex(g)} = 0' for g in exprs]),
                  P(f'Hệ này tương đương với hệ trên (khi $c_1 \\neq 0$). Thay ${sp.latex(w)} = 1/c_1$, '
                    'các phương trình cuối chỉ còn ít ẩn nên ta giải lần lượt từ dưới lên '
                    '(định lý khử).')]
        self.add('groebner', b)
        sols = tm.solve_groebner(eqs, unknowns, (G, gens, w))
        self.out['time_solve'] = round(time.time() - t0, 2)
        return sols

    def s_filter(self, sols, U_ans, basis):
        f = sp.sech if self.sech else sp.tanh
        zero = {basis: 0}
        kept, n_dup = [], 0
        for s in sols:
            if s.get(tm.c1, tm.c1) == 0 or any(v.has(sp.I) for v in s.values()):
                continue
            Us = U_ans.subs(s)
            if sp.simplify(Us - Us.subs(zero)) == 0:
                continue
            sol = sp.simplify(Us).subs(basis, f(tm.xi.subs(s)))
            if any(tm.same_solution(sol, old) for _, old in kept):
                n_dup += 1
                continue
            kept.append((s, sol))
        return kept, n_dup

    def s_result(self, kept, n_dup):
        if not kept:
            self.add('result', [P(r'Hệ trên không có nghiệm thực với $c_1 \neq 0$ cho $U$ khác hằng, '
                                  'nên phương trình không có nghiệm sóng chạy dạng này.')])
            return
        drop = ('nghiệm phức và nghiệm cho $U$ là hằng số' if self.solver == 'groebner'
                else r'các nghiệm có $c_1 = 0$, nghiệm phức và nghiệm cho $U$ là hằng số')
        b = [P(f'Giải hệ (bỏ {drop}), ta được' + (':' if len(kept) > 1 else ''))]
        # mỗi trường hợp -> (cond, nghiệm v hoặc None, [các nghiệm u])
        # căn bậc chẵn: -v^M cũng là nghiệm khi phương trình không đổi (sai khác dấu) với u -> -u
        p0 = sp.expand(self.pde0)
        flip = sp.expand(self.pde0.subs(U, -U).doit())
        odd = bool(self.k) and self.k.q % 2 == 0 and flip in (p0, -p0)
        groups = []
        for cond, sol in kept:
            if not self.k:
                groups.append((cond, None, [sol]))
            else:
                u1 = sol**self.k
                groups.append((cond, sol, [u1, -u1] if odd else [u1]))
        n_sol = sum(len(us) for *_, us in groups)
        multi = n_sol > 1
        free, i = set(), 0
        for g, (cond, vsol, us) in enumerate(groups, 1):
            if len(groups) > 1:
                b.append(P(f'**Trường hợp {g}:** ${_cond_latex(cond)}$. Khi đó'))
            else:
                b.append(MATH(_cond_latex(cond) + '.'))
                b.append(P('Vậy phương trình có nghiệm' + (' (trở lại biến $u$)' if vsol is not None
                                                           else '')))
            if vsol is not None:
                b.append(MATH(rf'{self.fname}(x,t) = {sp.latex(vsol)},'))
            for sol in us:
                i += 1
                name = f'u_{{{i}}}' if multi else 'u'
                free |= {s for s in sol.free_symbols if s in (tm.c1, tm.c2)}
                via = ''
                if vsol is not None:
                    via = ('-' if sol is not us[0] else '') + rf'{self.fname}^{{{sp.latex(self.k)}}} = '
                b.append(MATH(rf'{name}(x,t) = {via}{sp.latex(sol)}.'))
                if not self.verify:
                    ok = None
                elif vsol is None:
                    ok = tm.verify(self.pde0, U, sol, cond)
                elif sol is us[0]:
                    # rút gọn trực tiếp với lũy thừa phân số rất chậm: thử v trong phương trình
                    # theo v (tương đương phương trình ban đầu khi v != 0)
                    ok = tm.verify(self.pde, self.fn, vsol, cond)
                else:
                    ok = self.out['solutions'][-1]['verified']   # -u cùng thỏa nhờ tính đối xứng
                self.out['solutions'].append({
                    'latex': sp.latex(sol), 'text': str(sol), 'verified': ok,
                    'cond': [f'{sp.latex(k)} = {sp.latex(v)}' for k, v in cond.items()],
                    'symbols': sorted(str(s) for s in sol.free_symbols if s not in (tm.x, tm.t)),
                })
        if self.k:
            root = (f'\\sqrt[{self.k.q}]{{{self.fname}}}' if self.k.q > 2
                    else f'\\sqrt{{{self.fname}}}')
            note = (f'Ở đây ${self.fname}^{{{sp.latex(self.k)}}} = '
                    + (f'\\left({root}\\right)^{{{self.k.p}}}$' if self.k.p != 1 else f'{root}$')
                    + (f', cần ${self.fname} \\geq 0$' if self.k.q % 2 == 0
                       else f' với căn bậc ${self.k.q}$ thực') + '.')
            b.append(P(note))
        if n_dup:
            b.append(P(r'Các nghiệm còn lại của hệ chỉ đổi dấu $\xi$ nên cho lại các hàm $u$ ở trên.'))
        consts = [r'\Delta'] + [sp.latex(c) for c in (tm.c1, tm.c2) if c in free]
        tail = ('trong đó ' + ', '.join(f'${c}$' for c in consts)
                + (' là các hằng số tùy ý' if len(consts) > 1 else ' là hằng số tùy ý')
                + (r' ($c_1 \neq 0$)' if tm.c1 in free else '') + '.')
        if multi:
            b.append(P(f'Vậy phương trình có {n_sol} nghiệm sóng chạy '
                       + ', '.join(f'$u_{{{i}}}$' for i in range(1, n_sol + 1))
                       + ' ở trên, ' + tail))
        else:
            b.append(P(tail[0].upper() + tail[1:]))
        if self.verify:
            bad = [i for i, s in enumerate(self.out['solutions'], 1) if not s['verified']]
            if not bad and self.k:
                b.append(P(f'Thử lại: thay ${self.fname}$ vào phương trình theo ${self.fname}$ ở trên, '
                           f'vế trái rút gọn được về $0$; phương trình này tương đương phương trình '
                           f'ban đầu khi ${self.fname} \\neq 0$'
                           + (r' (và phương trình ban đầu không đổi khi thay $u$ bởi $-u$ nên '
                              r'$-' + self.fname + '^{' + sp.latex(self.k) + '}$ cũng là nghiệm)'
                              if odd else '') + '.'))
            elif not bad:
                b.append(P('Thử lại: thay ' + ('các nghiệm' if multi else 'nghiệm')
                           + ' vào phương trình ban đầu, vế trái rút gọn được về $0$.'))
            else:
                b.append(P('Thử lại: máy chưa rút gọn được vế trái về $0$ với '
                           + ', '.join(f'$u_{{{i}}}$' for i in bad) + '.'))
        self.add('result', b)


def _worker(req, q):
    try:
        q.put(('ok', solve(req)))
    except ValueError as e:
        q.put(('err', str(e)))
    except Exception as e:
        q.put(('err', f'{type(e).__name__}: {e}'))


METHOD_NAMES = {'tanh': 'tanh', 'sech': 'sech'}
AUTO_ORDER = ['tanh', 'sech']                          # từ nhanh đến chậm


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
        one = len(d['solutions']) == 1
        for i, s in enumerate(d['solutions'], 1):
            name = '$u$' if one else f'$u_{{{i}}}$'
            if s['same_as']:
                refs = ', '.join(f'nghiệm {r["index"]} của **{r["name"]}**' for r in s['same_as'])
                lines.append(f'{name} trùng {refs}.')
            else:
                lines.append(f'{name} **chỉ phương pháp này tìm ra**.')
        step = next((st for st in d['steps'] if st['key'] == 'result'), None)
        if step:
            step['blocks'].append(P('Nhận xét (so với các phương pháp khác): ' + ' '.join(lines)))


def run_auto(req, timeout):
    """Chạy song song cả hai phương pháp, mỗi phương pháp một tiến trình, chung một hạn chót."""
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
