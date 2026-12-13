"""
Kiểm chứng số: giải PDE bằng phương pháp số với điều kiện đầu lấy từ nghiệm
chính xác (tìm bởi phương pháp tanh), rồi so sánh tại thời điểm T.
Ký hiệu theo báo cáo: xi = c1*x + c2*t + Delta.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# KdV
def kdv_exact(x, t, c1=1.0, x0=-10.0):
    # từ phương pháp tanh/sech: u = (12 c1^3 sech^2 xi - 4 c1^3 - c2) / (6 c1);
    # u -> 0 ở vô cực khi c2 = -4 c1^3, khi đó u = 2 c1^2 sech^2 xi.
    # Delta = -c1 x0: đỉnh sóng tại x0 lúc t = 0.
    c2, Delta = -4 * c1**3, -c1 * x0
    return 2 * c1**2 / np.cosh(c1 * x + c2 * t + Delta)**2


def kdv_numeric(T=4.0, L=60.0, N=256, c1=1.0):
    x = np.linspace(-L / 2, L / 2, N, endpoint=False)
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    u0 = kdv_exact(x, 0.0, c1)

    def rhs(t, v):                     # v = exp(-i k^3 t) * u_hat
        E = np.exp(1j * k**3 * t)
        u = np.real(np.fft.ifft(E * v))
        return -np.exp(-1j * k**3 * t) * 3j * k * np.fft.fft(u**2)

    sol = solve_ivp(rhs, (0, T), np.fft.fft(u0).astype(complex),
                    method='RK45', rtol=1e-10, atol=1e-12)
    uT = np.real(np.fft.ifft(np.exp(1j * k**3 * T) * sol.y[:, -1]))
    return x, u0, uT, kdv_exact(x, T, c1)


# Burgers
def burgers_exact(x, t, c1=1.0, c2=-0.5, nu=0.5, Delta=0.0):
    # từ phương pháp tanh: u = -c2/c1 - 2 c1 nu tanh(c1 x + c2 t + Delta)
    return -c2 / c1 - 2 * c1 * nu * np.tanh(c1 * x + c2 * t + Delta)


def burgers_numeric(T=4.0, L=40.0, N=801, nu=0.5, c1=1.0, c2=-0.5):
    x = np.linspace(-L / 2, L / 2, N)
    dx = x[1] - x[0]
    u0 = burgers_exact(x, 0.0, c1, c2, nu)

    def rhs(t, u):
        du = np.zeros_like(u)
        ux = (u[2:] - u[:-2]) / (2 * dx)
        uxx = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        du[1:-1] = -u[1:-1] * ux + nu * uxx
        # biên Dirichlet: giữ theo nghiệm chính xác
        du[0] = (burgers_exact(x[0], t + 1e-6, c1, c2, nu)
                 - burgers_exact(x[0], t, c1, c2, nu)) / 1e-6
        du[-1] = (burgers_exact(x[-1], t + 1e-6, c1, c2, nu)
                  - burgers_exact(x[-1], t, c1, c2, nu)) / 1e-6
        return du

    sol = solve_ivp(rhs, (0, T), u0, method='BDF', rtol=1e-8, atol=1e-10)
    return x, u0, sol.y[:, -1], burgers_exact(x, T, c1, c2, nu)


if __name__ == '__main__':
    T = 4.0
    xk, k0, kT, kex = kdv_numeric(T)
    xb, b0, bT, bex = burgers_numeric(T)
    ek, eb = np.max(np.abs(kT - kex)), np.max(np.abs(bT - bex))
    print(f'KdV     : max |u_num - u_exact| tại T={T}: {ek:.2e}')
    print(f'Burgers : max |u_num - u_exact| tại T={T}: {eb:.2e}')

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(xk, k0, 'k:', label='t = 0')
    ax[0].plot(xk, kex, 'C0-', lw=2, label=f'chính xác, t = {T:g}')
    ax[0].plot(xk[::4], kT[::4], 'C3o', ms=3, label=f'số (phổ), t = {T:g}')
    ax[0].set_title('KdV')
    ax[1].plot(xb, b0, 'k:', label='t = 0')
    ax[1].plot(xb, bex, 'C0-', lw=2, label=f'chính xác, t = {T:g}')
    ax[1].plot(xb[::20], bT[::20], 'C3o', ms=3, label=f'số (sai phân), t = {T:g}')
    ax[1].set_title('Burgers')
    for a in ax:
        a.set_xlabel('x'); a.set_ylabel('u'); a.legend(fontsize=8); a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig('numerical_check.png', dpi=150)
    print('Đã lưu numerical_check.png')
