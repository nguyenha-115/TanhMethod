"""
Trực quan hóa nghiệm của phương pháp tanh: ảnh động soliton KdV và kink Allen-Cahn
lan truyền (nghiệm đóng từ phương pháp tanh).
Đầu ra: travelling.gif
Ký hiệu theo báo cáo: xi = c1*x + c2*t + Delta.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def kdv_soliton(x, t, c1, x0=0.0):
    # u = 2 c1^2 sech^2(xi) với c2 = -4 c1^3 (u -> 0 ở vô cực), Delta = -c1 x0
    c2, Delta = -4 * c1**3, -c1 * x0
    return 2 * c1**2 / np.cosh(c1 * x + c2 * t + Delta)**2


def allen_cahn_front(x, t):                  # c1 = sqrt2/4, c2 = -3/4 (vận tốc -c2/c1 = 3/sqrt2)
    c1, c2, Delta = np.sqrt(2) / 4, -3 / 4, 0.0
    return 0.5 * (1 - np.tanh(c1 * x + c2 * t + Delta))


def make_travelling(fn='travelling.gif'):
    x1 = np.linspace(-10, 30, 600)
    x2 = np.linspace(-15, 35, 600)
    ts = np.linspace(0, 5, 60)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, col in [(1.0, 'C0'), (0.7, 'C1')]:
        ax[0].plot(x1, kdv_soliton(x1, 0, k, -5), ':', color=col, lw=1)
    l1 = [ax[0].plot([], [], color=col, lw=2,
                     label=f'$c_1={k}$, $c_2={-4*k**3:.3g}$')[0]
          for k, col in [(1.0, 'C0'), (0.7, 'C1')]]
    ax[0].set(xlim=(-10, 30), ylim=(-0.1, 2.3), xlabel='x', ylabel='u',
              title='KdV: $2c_1^2\\mathrm{sech}^2\\xi$ ($c_2 = -4c_1^3$)')
    ax[0].legend(loc='upper right', fontsize=8)
    l2, = ax[1].plot([], [], 'C3', lw=2)
    ax[1].plot(x2, allen_cahn_front(x2, 0), 'k:', lw=1)
    ax[1].set(xlim=(-15, 35), ylim=(-0.1, 1.1), xlabel='x', ylabel='u',
              title='Allen–Cahn: sóng front, $c_1 = \\sqrt{2}/4$, $c_2 = -3/4$')
    tt = fig.text(0.5, 0.01, '', ha='center')
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    def upd(i):
        t = ts[i]
        for k, ln in zip([1.0, 0.7], l1):
            ln.set_data(x1, kdv_soliton(x1, t, k, -5))
        l2.set_data(x2, allen_cahn_front(x2, t))
        tt.set_text(f't = {t:.2f}')
        return l1 + [l2, tt]
    FuncAnimation(fig, upd, frames=len(ts), blit=False).save(
        fn, writer=PillowWriter(fps=15), dpi=80)
    plt.close(fig)


if __name__ == '__main__':
    make_travelling()
    print('Đã lưu travelling.gif')
