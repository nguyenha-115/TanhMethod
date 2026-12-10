# Phương pháp tanh – tính toán ký hiệu tìm nghiệm sóng chạy của PDE phi tuyến

Dự án cài đặt **phương pháp tanh** (và biến thể **tanh-coth**) bằng thư viện đại số máy tính **SymPy**. Mục đích là tự động tìm nghiệm sóng chạy (soliton, kink) dạng đóng của các PDE phi tuyến đa thức, kiểm chứng nghiệm bằng tính toán ký hiệu, rồi kiểm chứng thêm bằng phương pháp số.


## 1. Cấu trúc thư mục

| File | Vai trò |
|---|---|
| `tanh_method.py` | Thư viện lõi: balance, ansatz, giải hệ đại số, loại trùng, kiểm chứng |
| `examples.py` | Chạy trên các PDE kinh điển (KdV, Burgers, Fisher, Allen-Cahn, KdV-Burgers, mKdV) |
| `test_more.py` | Thử thêm: Kuramoto-Sivashinsky, Fisher tổng quát (kiểm tra balance), tanh-coth cho Allen-Cahn |
| `parkes_check.py` | Kiểm chứng nhận xét của Parkes (2010) về tính dư thừa của tanh-coth |
| `numerical_check.py` | Kiểm chứng số: so nghiệm số với nghiệm chính xác của KdV và Burgers, xuất `numerical_check.png` |

## 2. Cơ sở thuật toán

Cho PDE đa thức `F(u, u_x, u_t, u_xx, ...) = 0`. Các bước (theo Malfliet & Hereman 1996; Baldwin et al. 2004):

1. **Đổi biến sóng chạy**: `u(x,t) = U(ξ)`, `ξ = μ(x − c·t)`.
2. **Đổi biến** `Y = tanh ξ`, khi đó `d/dξ = (1 − Y²)·d/dY`. Mỗi lần lấy đạo hàm làm bậc theo `Y` tăng thêm 1.
3. **Cân bằng (balance)**: tìm bậc `M` bằng cách cho số hạng phi tuyến và số hạng đạo hàm cao nhất cùng bậc.
4. **Ansatz**: `U = Σ_{i=0}^{M} a_i Y^i`. Với tanh-coth thêm `Σ_{i=1}^{M} b_i Y^{-i}`.
5. Thay vào PDE, cho hệ số của từng lũy thừa `Y` bằng 0, thu được **hệ đại số phi tuyến** theo `a_i, b_i, μ, c` (và các tham số của PDE nếu cho phép ràng buộc).
6. Giải hệ bằng `sympy.solve`; loại nghiệm tầm thường (μ = 0, nghiệm hằng, nghiệm phức nếu `real_only`).
7. **Kiểm chứng**: thay nghiệm ngược vào PDE và rút gọn về 0.

## 3. Các hàm chính trong `tanh_method.py`

- `term_degrees(pde, u)`: với mỗi số hạng, trả về bậc cao nhất theo `Y` dưới dạng `a·M + b`.
- `balance(pde, u)`: trả về danh sách các ứng viên `M` (có thể là phân số). Nếu không có `M` nguyên, `tanh_method` báo lỗi và gợi ý đổi biến `u = v^(1/M)`.
- `reduce_to_Y(pde, u, U)`: thay `u(x,t) = U(Y)` vào PDE, thay đạo hàm cấp cao trước để tránh thay nhầm `u` bên trong, trả về đa thức theo `Y`.
- `tanh_method(pde, u, M=None, coth=False, params=(), real_only=True, verbose=True)`: hàm giải chính, trả về danh sách cặp `(điều kiện, nghiệm)`.
  - `M=None`: tự tính bằng balance.
  - `coth=True`: dùng ansatz tanh-coth (Wazwaz).
  - `params`: các tham số của PDE được phép ràng buộc (ví dụ `nu`, `alpha`).
  - Khử trùng lặp nghiệm bằng `same_solution` (nghiệm `(μ, a_lẻ)` và `(−μ, −a_lẻ)` là một).
- `same_solution(f, g)`: so sánh hai nghiệm bằng cách viết lại theo `exp` rồi rút gọn hiệu số.
- `verify(pde, u, sol, cond=None)`: thay nghiệm vào PDE và kiểm tra rút gọn về 0. `cond` là điều kiện ràng buộc tham số đi kèm nghiệm.

## 4. Các PDE được thử (`examples.py`)

| PDE | Phương trình |
|---|---|
| KdV | `u_t + 6 u u_x + u_xxx = 0` |
| Burgers | `u_t + u u_x − ν u_xx = 0` |
| Fisher | `u_t − u_xx − u(1 − u) = 0` |
| Allen-Cahn | `u_t − u_xx − u + u³ = 0` |
| KdV-Burgers | `u_t + u u_x − α u_xx + β u_xxx = 0` |
| mKdV (defocusing) | `u_t − 6 u² u_x + u_xxx = 0` |
| mKdV (focusing) | `u_t + 6 u² u_x + u_xxx = 0` |

Với mỗi PDE, chương trình in nghiệm tìm được, điều kiện tham số, kết quả kiểm chứng (`True/False`) và thời gian chạy.

## 5. Thử nghiệm bổ sung (`test_more.py`)

- **Kuramoto-Sivashinsky** `u_t + u u_x + u_xx + u_xxxx = 0`: PDE bậc 4.
- **Fisher tổng quát** `u_t − u_xx − u(1 − u⁴) = 0`: chỉ in các ứng viên `M` từ balance (kiểm tra trường hợp `M` không nguyên).
- **Tanh-coth cho Allen-Cahn**: so sánh với ansatz tanh thuần.

## 6. Kiểm chứng nhận xét của Parkes (`parkes_check.py`)

Parkes (2010) nhận xét rằng nhiều nghiệm của phương pháp tanh-coth thực chất chỉ là nghiệm tanh trùng lặp, hoặc là nghiệm tanh sau khi thay `tanh → coth` (có thể kèm đối số gấp đôi). Script phân loại từng nghiệm tanh-coth của Allen-Cahn, Burgers (ν = 1) và KdV thành ba nhóm:

- trùng nghiệm tanh;
- tanh → coth (có thể kèm đối số ×2);
- mới thật sự.

Cuối mỗi PDE in số nghiệm tanh, số nghiệm tanh-coth và số nghiệm “mới thật sự”.

## 7. Kiểm chứng số (`numerical_check.py`)

Dùng nghiệm chính xác từ phương pháp tanh làm điều kiện đầu, giải PDE bằng phương pháp số, rồi so với nghiệm chính xác tại `T = 4`.

- **KdV**: soliton `u = 2μ² sech²(μ(x − x₀ − 4μ² t))`. Giải bằng phương pháp phổ Fourier + thừa số tích phân, tích phân thời gian bằng RK45 (`rtol = 1e-10`).
- **Burgers**: kink `u = c − 2μν tanh(μ(x − c t))`. Giải bằng sai phân hữu hạn trung tâm + method of lines, biên Dirichlet lấy theo nghiệm chính xác, tích phân bằng BDF.

Chương trình in sai số cực đại `max |u_num − u_exact|` và lưu đồ thị `numerical_check.png`.

## 8. Cách chạy

Yêu cầu: Python 3, `sympy`, `numpy`, `scipy`, `matplotlib`.

```bash
python examples.py         # các PDE kinh điển + kiểm chứng ký hiệu
python test_more.py        # Kuramoto-Sivashinsky, Fisher tổng quát, tanh-coth
python parkes_check.py     # phân loại nghiệm tanh-coth theo Parkes
python numerical_check.py  # kiểm chứng số, xuất numerical_check.png
```

Dùng như thư viện:

```python
import sympy as sp
from tanh_method import x, t, tanh_method, verify

u = sp.Function('u')(x, t)
pde = u.diff(t) + 6*u*u.diff(x) + u.diff(x, 3)   # KdV

for cond, sol in tanh_method(pde, u):
    print(sol, verify(pde, u, sol, cond))
```

## 9. Hạn chế

- Chỉ áp dụng cho PDE **đa thức** theo `u` và các đạo hàm của nó.
- Cần `M` nguyên dương từ balance; nếu không, phải đổi biến trước.
- `sympy.solve` có thể chậm hoặc không giải được hệ lớn (PDE bậc cao, nhiều tham số).
- Ansatz tanh-coth thường cho nghiệm trùng lặp (xem mục 6), nên cần bước khử trùng.
- Chỉ tìm nghiệm sóng chạy dạng tanh/coth/sech; không bao phủ các họ nghiệm khác (elliptic, hữu tỉ...).

## 10. Phương pháp sech (đã thêm)

Hàm `sech_method(pde, u, M=None, params=(), real_only=True)` trong `tanh_method.py`, dùng ansatz `U = Σ_{i=0}^{M} a_i S^i`, `S = sech ξ`.

- Đạo hàm: `S' = −S·T`, `T' = S²`, `T² = 1 − S²`. Mọi biểu thức có dạng `p(S) + T·q(S)`; cả `p` và `q` phải triệt tiêu, hệ số từng lũy thừa của `S` cho hệ đại số.
- Balance riêng (`balance_sech`): đạo hàm cấp `n` làm bậc theo `S` tăng `2·⌈n/2⌉` (cấp lẻ chỉ thêm thừa số `T`).
- Kết quả (chạy trong `examples.py`):
  - KdV: `M = 2`, `u = c/6 − 2μ²/3 + 2μ² sech²(μ(x − ct))`, kiểm chứng True.
  - mKdV hội tụ `u_t + 6u²u_x + u_xxx = 0`: `M = 1`, `u = ±μ sech(μ(x − μ²t))`, kiểm chứng True. Đây là nghiệm thực mà phương pháp tanh không tìm được.

  ## Note
- Bài báo nên trình bày: Malfliet & Hereman (1996) cho phần lý thuyết. Baldwin, Göktaş, Hereman et al. (2004) cho phần đại số máy tính: bài này viết thuật toán tanh thành chương trình tự động trên Mathematica, rất hợp với môn học. Bảng ở mục 2 liệt kê thêm 6 bài liên quan và vai trò của từng bài.
- Phần thực hành đã làm và chạy xong: chương trình SymPy khoảng 160 dòng tự làm đủ 7 bước, kể cả tự tính bậc M.
    - Nó tìm lại đúng nghiệm đã biết của 7 phương trình: KdV, Burgers, Fisher, Allen–Cahn, KdV–Burgers, Kuramoto–Sivashinsky và mKdV phân kỳ. Mỗi phương trình chạy dưới 5 giây, và mọi nghiệm đều được thế ngược vào PDE để kiểm tra.
    - Với mKdV hội tụ, phương pháp tanh không tìm được nghiệm thực (giới hạn của phương pháp); phương pháp sech (mục 10) khắc phục, cho `u = ±μ sech(μ(x − μ²t))`.
- Kiểm tra bằng giải số: so nghiệm chính xác với lời giải số tại t = 4, sai số lớn nhất là 6,4·10⁻⁹ với KdV và 4,3·10⁻⁴ với Burgers.
- Đóng góp đơn giản đã có sẵn: mình cho máy kiểm tra lại nhận xét của Parkes (2010). Trên 3 phương trình thử, biến thể tanh-coth không cho nghiệm nào thật sự mới. Các nghiệm thêm chỉ là nghiệm tanh viết lại dạng coth, có khi kèm đối số gấp đôi.
- Đóng góp thêm nhóm tự chọn (mục 7B): mình gợi ý B3 + B4 là nhẹ nhất: so sánh solve với cơ sở Gröbner, và chạy thêm vài phương trình mới. Nếu muốn đề tài hay hơn thì làm B1, thêm phương pháp sech để giải được mKdV hội tụ.