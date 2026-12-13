"""Đo thời gian giải hệ đại số bằng cơ sở Gröbner và bằng sp.solve (Bảng 5 của báo cáo).

Mỗi lần đo chạy trong một tiến trình Python riêng, để bộ nhớ đệm của SymPy từ lần trước
không làm lần sau nhanh hơn. Mỗi (phương trình, cách giải) đo REPEAT lần, lấy trung vị.
Thời gian đo là lời gọi tanh_method (lập hệ, giải, lọc, khử trùng), không gồm kiểm chứng.

Chạy:   python bench_solvers.py            (mặc định 3 lần mỗi ô)
        python bench_solvers.py 5          (5 lần mỗi ô)
Kết quả: in ra màn hình, ghi output/bench_solvers.log và bang_5_thoi_gian.md (mã LaTeX).
"""
import contextlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SOLVERS = ('groebner', 'solve')
TIMEOUT = 900  # giây cho một lần đo

# (tên trong bảng, tên LaTeX, biểu thức PDE theo u, x, t và các tham số)
EQUATIONS = [
    ('KdV', 'KdV', 'u.diff(t) + 6*u*u.diff(x) + u.diff(x, 3)'),
    ('Burgers', 'Burgers', 'u.diff(t) + u*u.diff(x) - nu*u.diff(x, 2)'),
    ('Fisher', 'Fisher', 'u.diff(t) - u.diff(x, 2) - u*(1 - u)'),
    ('Allen-Cahn', 'Allen--Cahn', 'u.diff(t) - u.diff(x, 2) - u + u**3'),
    ('KdV-Burgers', 'KdV--Burgers',
     'u.diff(t) + u*u.diff(x) - alpha*u.diff(x, 2) + beta*u.diff(x, 3)'),
    ('Kuramoto-Sivashinsky', 'Kuramoto--Sivashinsky',
     'u.diff(t) + u*u.diff(x) + u.diff(x, 2) + u.diff(x, 4)'),
    ('mKdV phân kỳ', 'mKdV phân kỳ', 'u.diff(t) - 6*u**2*u.diff(x) + u.diff(x, 3)'),
    ('mKdV hội tụ', 'mKdV hội tụ', 'u.diff(t) + 6*u**2*u.diff(x) + u.diff(x, 3)'),
]


def measure_once(name, solver):
    """Chạy trong tiến trình con: giải một phương trình, in kết quả dạng JSON."""
    import sympy as sp
    from tanh_method import x, t, tanh_method
    u = sp.Function('u')(x, t)
    nu, alpha, beta = sp.symbols('nu alpha beta', positive=True)
    expr = next(e for n, _, e in EQUATIONS if n == name)
    pde = eval(expr, {'u': u, 'x': x, 't': t, 'nu': nu, 'alpha': alpha, 'beta': beta})
    buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        res = tanh_method(pde, u, solver=solver)
    dt = time.perf_counter() - t0
    m = re.search(r'bậc M=(\d+), (\d+) phương trình, (\d+) ẩn', buf.getvalue())
    print(json.dumps({'time': dt, 'M': int(m[1]), 'eqs': int(m[2]),
                      'unknowns': int(m[3]), 'nsol': len(res)}))


def run_child(name, solver):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    p = subprocess.run([sys.executable, os.path.abspath(__file__), '--one', name, solver],
                       cwd=ROOT, env=env, capture_output=True, text=True,
                       encoding='utf-8', timeout=TIMEOUT)
    if p.returncode != 0:
        raise RuntimeError(f'{name} / {solver} lỗi:\n{p.stderr}')
    return json.loads(p.stdout.strip().splitlines()[-1])


def fmt(v):
    return f'{v:.2f}'.replace('.', ',')


def latex_table(rows, repeat, machine):
    lines = [
        r'\begin{table}[H]',
        r'\centering',
        r'\caption{Thời gian giải (giây, trung vị của ' + str(repeat) +
        r' lần chạy) và số nghiệm thu được của hai cách giải}',
        r'\label{tab:groebner-vs-solve}',
        r'\begin{tabular}{lcccccc}',
        r'\toprule',
        r'Phương trình & $M$ & Hệ (pt / ẩn) & Gröbner & Giải trực tiếp & '
        r'Tỉ lệ & Số nghiệm \\',
        r'\midrule',
    ]
    for r in rows:
        g, s = r['groebner'], r['solve']
        nsol = (str(g['nsol']) if g['nsol'] == s['nsol']
                else f"{g['nsol']} / {s['nsol']}")
        lines.append(
            f"{r['latex']} & {g['M']} & {g['eqs']} / {g['unknowns']} & "
            f"{fmt(g['median'])} & {fmt(s['median'])} & "
            f"{fmt(g['median'] / s['median'])} & {nsol} \\\\")
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\par\smallskip\footnotesize Tỉ lệ = thời gian Gröbner / thời gian giải trực tiếp '
        r'(nhỏ hơn 1 nghĩa là Gröbner nhanh hơn). Thời gian gồm lập hệ, giải, lọc và khử '
        r'nghiệm trùng, không gồm kiểm chứng. Mỗi lần đo chạy trong một tiến trình riêng. '
        f'Máy: {machine}.',
        r'\end{table}',
    ]
    return '\n'.join(lines)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    repeat = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    import sympy
    machine = (f'{platform.processor() or platform.machine()}, Python '
               f'{platform.python_version()}, SymPy {sympy.__version__}')
    log_lines = [f'Đo {repeat} lần mỗi ô; {machine}', '']
    rows = []
    for name, latex, _ in EQUATIONS:
        row = {'name': name, 'latex': latex}
        for solver in SOLVERS:
            runs = []
            for _ in range(repeat):
                runs.append(run_child(name, solver))
            times = [r['time'] for r in runs]
            row[solver] = dict(runs[0], median=statistics.median(times), times=times)
            line = (f"{name:22s} {solver:9s} median {row[solver]['median']:8.2f}s  "
                    f"runs {', '.join(f'{v:.2f}' for v in times)}  "
                    f"nghiệm {runs[0]['nsol']}")
            print(line, flush=True)
            log_lines.append(line)
        rows.append(row)

    tex = latex_table(rows, repeat, machine)
    os.makedirs(os.path.join(ROOT, 'output'), exist_ok=True)
    with open(os.path.join(ROOT, 'output', 'bench_solvers.log'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines) + '\n\n' + tex + '\n')
    md = ['# Bảng 5: so sánh thời gian giải bằng Gröbner và giải trực tiếp', '',
          f'Sinh tự động bởi `python bench_solvers.py {repeat}`. '
          f'Cần `\\usepackage{{booktabs}}` và `\\usepackage{{float}}`.', '',
          '```latex', tex, '```', '',
          '## Số đo từng lần (giây)', '', '```', *log_lines, '```', '']
    with open(os.path.join(ROOT, 'bang_5_thoi_gian.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print('\n' + tex)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--one':
        measure_once(sys.argv[2], sys.argv[3])
    else:
        main()
