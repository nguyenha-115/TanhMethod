"""Chạy các script và lưu log/hình vào output/.  Dùng: python save_results.py [tên ...]"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'output')
SCRIPTS = ['examples', 'test_more', 'numerical_check', 'visualize']


def run(name):
    path = os.path.join(ROOT, name + '.py')
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1',
               MPLBACKEND='Agg', PYTHONPATH=ROOT)
    t0 = time.time()
    p = subprocess.run([sys.executable, path], cwd=OUT, env=env,
                       capture_output=True, text=True, encoding='utf-8')
    log = os.path.join(OUT, name + '.log')
    with open(log, 'w', encoding='utf-8') as f:
        f.write(p.stdout)
        if p.stderr:
            f.write('\n--- stderr ---\n' + p.stderr)
    status = 'OK' if p.returncode == 0 else f'LỖI (exit {p.returncode})'
    print(f'{name:16s} {status:12s} {time.time() - t0:6.1f}s -> output/{name}.log')
    return p.returncode == 0


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or SCRIPTS
    results = [run(n) for n in names]
    print('Xong. Kết quả trong:', OUT)
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
