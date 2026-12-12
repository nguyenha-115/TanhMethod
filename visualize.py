"""
Trực quan hóa nghiệm của phương pháp tanh
  (1) Ảnh động soliton KdV và kink Allen-Cahn lan truyền (nghiệm đóng từ phương pháp tanh)
  (2) Mô phỏng va chạm hai soliton KdV bằng bộ giải phổ; đo độ dịch pha và so với lý thuyết
Đầu ra: travelling.gif, kdv_collision.gif, kdv_collision.png, visualize_output.txt
Ký hiệu theo báo cáo: xi = c1*x + c2*t + Delta.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

# (1) lan truyền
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
              title='KdV: soliton $2c_1^2\\mathrm{sech}^2\\xi$ ($c_2 = -4c_1^3$)')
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


# (2) va chạm
L, N = 160.0, 1024
X = np.linspace(-60, 100, N, endpoint=False)
K = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
C1A, C1B, X1, X2, T = 1.2, 0.8, -25.0, -5.0, 14.0   # c1 của hai soliton, vị trí đầu, thời gian


def solve_collision(nt=141):
    u0 = kdv_soliton(X, 0, C1A, X1) + kdv_soliton(X, 0, C1B, X2)

    def rhs(t, v):                           # v = exp(-i k^3 t) u_hat
        u = np.real(np.fft.ifft(np.exp(1j * K**3 * t) * v))
        return -np.exp(-1j * K**3 * t) * 3j * K * np.fft.fft(u * u)
    ts = np.linspace(0, T, nt)
    sol = solve_ivp(rhs, (0, T), np.fft.fft(u0).astype(complex), t_eval=ts,
                    method='RK45', rtol=1e-10, atol=1e-12)
    U = np.array([np.real(np.fft.ifft(np.exp(1j * K**3 * t) * sol.y[:, i]))
                  for i, t in enumerate(ts)])
    return ts, U


def peak(u, x_guess):
    """Đỉnh sóng chính xác bằng nội suy Fourier, tìm cực đại quanh x_guess."""
    c = np.fft.fft(u) / N
    f = lambda x: -np.real(np.sum(c * np.exp(1j * K * (x - X[0]))))
    r = minimize_scalar(f, bracket=(x_guess - 0.3, x_guess, x_guess + 0.3),
                        tol=1e-12)
    return r.x, -r.fun


def main():
    log = []
    make_travelling()
    log.append('Đã lưu travelling.gif')

    ts, U = solve_collision()
    # --- đo đỉnh sau va chạm, so với quỹ đạo tự do
    uT = U[-1]
    big = X[np.argmax(np.where(X > 40, uT, -1))]
    small = X[np.argmax(np.where((X > 15) & (X < 40), uT, -1))]
    xb, hb = peak(uT, big)
    xs, hs = peak(uT, small)
    # quỹ đạo tự do: đỉnh tại xi = 0, tức x = x0 - (c2/c1) t = x0 + 4 c1^2 t
    free_b, free_s = X1 + 4 * C1A**2 * T, X2 + 4 * C1B**2 * T
    shift_b, shift_s = xb - free_b, xs - free_s
    th_b = np.log((C1A + C1B) / (C1A - C1B)) / C1A
    th_s = -np.log((C1A + C1B) / (C1A - C1B)) / C1B
    log += [
        f'Soliton lớn  c1={C1A}: biên độ lý thuyết {2*C1A**2:.6f}, đo {hb:.6f}',
        f'Soliton nhỏ  c1={C1B}: biên độ lý thuyết {2*C1B**2:.6f}, đo {hs:.6f}',
        f'Độ dịch pha soliton lớn: đo {shift_b:+.4f}, lý thuyết {th_b:+.4f}',
        f'Độ dịch pha soliton nhỏ: đo {shift_s:+.4f}, lý thuyết {th_s:+.4f}',
        f'Bảo toàn khối lượng  max|int u(T) - int u(0)| = '
        f'{abs(np.trapezoid(uT, X) - np.trapezoid(U[0], X)):.2e}',
    ]

    # --- hình tĩnh: ảnh chụp + bản đồ không-thời gian
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for t_s, col in [(0, 'k'), (5, 'C2'), (6.5, 'C1'), (8, 'C3'), (14, 'C0')]:
        i = int(round(t_s / T * (len(ts) - 1)))
        ax[0].plot(X, U[i] + 0 * t_s, color=col, lw=1.6, label=f't = {ts[i]:g}')
    ax[0].set(xlim=(-40, 80), xlabel='x', ylabel='u', title='Va chạm hai soliton KdV')
    ax[0].legend(fontsize=8)
    im = ax[1].pcolormesh(X, ts, U, shading='auto', cmap='viridis')
    fig.colorbar(im, ax=ax[1], label='u')
    ax[1].set(xlim=(-40, 80), xlabel='x', ylabel='t',
              title='Bản đồ không–thời gian: hai đường thẳng dịch pha sau va chạm')
    ax[1].plot([X1, free_b], [0, T], 'w--', lw=1)
    ax[1].plot([X2, free_s], [0, T], 'w--', lw=1)
    plt.tight_layout()
    plt.savefig('kdv_collision.png', dpi=150)
    plt.close(fig)

    # --- ảnh động va chạm
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ln, = ax.plot([], [], 'C0', lw=2)
    ax.set(xlim=(-40, 80), ylim=(-0.2, 3.2), xlabel='x', ylabel='u',
           title='Va chạm hai soliton KdV (bộ giải phổ)')
    tt = ax.text(0.02, 0.9, '', transform=ax.transAxes)

    def upd(i):
        ln.set_data(X, U[i]); tt.set_text(f't = {ts[i]:.1f}')
        return ln, tt
    FuncAnimation(fig, upd, frames=len(ts), blit=False).save(
        'kdv_collision.gif', writer=PillowWriter(fps=20), dpi=80)
    plt.close(fig)
    log.append('Đã lưu kdv_collision.png, kdv_collision.gif')
    with open('visualize_output.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
