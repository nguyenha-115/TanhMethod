# Tìm nghiệm sóng chạy của PDE phi tuyến bằng tính toán ký hiệu

## Đề tài thực hiện

- Cài đặt phương pháp tanh bằng thư viện đại số máy tính và kèm theo sech.
- Chương trình tự động thực hiện đủ các bước:
  1. Đổi biến sóng chạy `u(x,t) = U(ξ)`, `ξ = c₁x + c₂t + Δ`.
  2. Đặt `T = tanh ξ` (hoặc `S = sech ξ`), đưa PDE về phương trình đa thức.
  3. Tự tính bậc `M` bằng phép cân bằng (balance).
  4. Thay ansatz `U = Σ aᵢ Tⁱ`, cho các hệ số bằng 0 để được hệ đại số.
  5. Giải hệ bằng **cơ sở Gröbner**, loại nghiệm tầm thường và nghiệm trùng lặp.
  6. Thay nghiệm ngược vào PDE để kiểm chứng ký hiệu.
- Đã tìm lại đúng nghiệm đã biết của KdV, Burgers, Fisher, Allen–Cahn, KdV–Burgers, Kuramoto–Sivashinsky và mKdV. Mọi nghiệm đều được kiểm chứng.
- Phương pháp tanh không tìm được nghiệm thực cho mKdV hội tụ. Phương pháp sech khắc phục được và cho nghiệm `u = ±c₁ sech(c₁x − c₁³t + Δ)`.
- Kiểm chứng thêm bằng phương pháp số tại t = 4: sai số lớn nhất là 6,4·10⁻⁹ với KdV (phương pháp phổ) và 4,3·10⁻⁴ với Burgers (sai phân hữu hạn).
- Có giao diện web để nhập PDE bất kỳ, xem lời giải từng bước và vẽ đồ thị nghiệm.

## Cấu trúc

| File | Vai trò |
|---|---|
| `tanh_method.py` | Thư viện lõi (balance, ansatz, giải hệ, kiểm chứng) |
| `examples.py` | Chạy trên các PDE kinh điển |
| `test_more.py` | Kuramoto–Sivashinsky, Fisher tổng quát |
| `numerical_check.py` | Kiểm chứng số |
| `visualize.py` | Ảnh động nghiệm sóng chạy |
| `save_results.py` | Chạy tất cả, lưu kết quả vào `output/` |
| `web/` | Giao diện web local |

## Cách chạy

Cài thư viện:

```bash
pip install -r requirements.txt
```

Chạy từng phần:

```bash
python examples.py         # các PDE kinh điển + kiểm chứng
python test_more.py        # thử nghiệm bổ sung
python numerical_check.py  # kiểm chứng số
python visualize.py        # ảnh động nghiệm sóng chạy
```

Giao diện web local (tự mở trình duyệt tại http://127.0.0.1:8000):

```bash
python web/server.py
```

Hoặc
```bash
firebase deploy --only hosting
# dùng khi sửa fontend
# mặc định link: https://tanhmethod.web.app
```

Để dùng phương pháp tanh như thư viện, sử dụng đoạn mã sau:

```python
import sympy as sp
from tanh_method import x, t, tanh_method, verify

u = sp.Function('u')(x, t)
pde = u.diff(t) + 6*u*u.diff(x) + u.diff(x, 3)   # KdV

for cond, sol in tanh_method(pde, u):
    print(sol, verify(pde, u, sol, cond))
```
