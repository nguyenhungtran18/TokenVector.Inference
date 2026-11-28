# Hướng dẫn benchmark: TokenVector vs PyTorch (GPT2-medium)

Thư mục này chứa **toàn bộ** file cần thiết để chạy lại benchmark cuối cùng.
Chỉ giữ kết quả cuối; các bản benchmark cũ đã xoá.

## Kết quả cuối (Kaggle T4, 12 update mỗi bên)

| implementation | median ms/step | speedup | loss sau 12 update | step tăng |
| :--- | ---: | ---: | ---: | ---: |
| PyTorch eager, lr 5e-5 | 465.2 | 1.00x | **0.1457** | - |
| TokenVector `.tkv`, lr 2e-4 | 222.4 | **2.09x** | 0.1693 | **0** |

**Chưa đạt yêu cầu `loss TKV <= PyTorch`** (chênh 0.0236 nat). TKV thắng tốc độ
và giảm loss đơn điệu, nhưng vẫn thua loss. Xem `BENCHMARKS.md` / `BENCHMARKS_VI.md`.

## Danh sách file

| file | vai trò |
| :--- | :--- |
| `BENCHMARKS.md`, `BENCHMARKS_VI.md` | kết quả cuối (EN/VI) |
| `export_gpt2m_weights.py` | xuất trọng số gpt2-medium + split train/held-out ra blob 1.4 GB |
| `ilgpt2_real10.tkv` | bản snapshot trainer TKV dùng cho số liệu cuối (giống hệt bản trong `cuda-backend/.../examples/`) |
| `train_real.py` | so sánh PyTorch eager vs TKV, 12 update, in `GRADCHK` + bảng |
| `train_tkv_only.py` | **chỉ** chạy TKV, tự lưu weight ra `tkv_trained_weights.bin` |
| `test_trained.py` | đo CE + sinh text từ model PyTorch (`trained_gpt2m.pt`) |
| `test_tkv_trained.py` | đo CE + sinh text từ weight **do TKV tự lưu** |
| `KAGGLE_ILGPT2_TRAIN_N_CLEAN_2026-11-26.ipynb` | notebook 1: load weights → train (PyTorch rồi TKV) → test |
| `KAGGLE_TKV_INDEPENDENT_2026-11-28.ipynb` | notebook 2: load weights → train **chỉ TKV** → test AI do TKV train |

Không có torch trong đường chạy của TKV; torch chỉ làm chuẩn đối chiếu và
dùng để **đọc** trọng số ở bước test.

## Chạy lại trên Kaggle — dùng TÀI KHOẢN CỦA BẠN

Không cần truy cập vào notebook hay tài khoản Kaggle của tác giả. Các notebook
tự clone **repo GitHub public** (`nguyenhungtran18/TokenVector.Inference`, nhánh
`main`) và tự tạo lại trọng số, nên không phụ thuộc vào `/kaggle/working` của ai khác.

1. Clone repo này về máy (bản chất là public):
   ```powershell
   git clone https://github.com/nguyenhungtran18/TokenVector.Inference.git
   ```
2. Đăng nhập Kaggle **bằng tài khoản của bạn** → `Create → New Notebook`
   (chọn CPU/GPU tuỳ, cell 1 sẽ cài .NET 10; chọn T4 GPU nếu muốn tốc độ như bảng).
3. Trong notebook của bạn: `File → Import Notebook` → upload một trong hai file:
   - `benchmark/KAGGLE_ILGPT2_TRAIN_N_CLEAN_2026-11-26.ipynb` (so sánh PyTorch vs TKV), hoặc
   - `benchmark/KAGGLE_TKV_INDEPENDENT_2026-11-28.ipynb` (chỉ TKV train + test AI).
   Nếu nút Import bị mờ, bấm `Browse Files` trước, chọn file, rồi bấm `Import`.
4. **Run All**. Lần đầu cell 2 export trọng số (~1.4 GB, ~10 phút); các lần sau
   trong cùng session của bạn file được cache nên nhanh hơn.
5. Khi nút `Run All` hiện lại → `Run → Stop session` (tiết kiệm quota GPU) → đọc output.
6. Muốn giữ lại: `Save Version` hoặc `File → Save` trong notebook của bạn.

Kết quả mong đợi (HEAD hiển thị là HEAD repo lúc bạn clone, không nhất thiết
bằng `4036376` ở trên nếu repo đã có commit mới):
- notebook 1: `clone rc=0`, `BENCH TABLE`, `test rc=0`;
- notebook 2: `TKV-only rc=0`, `TKV SAVED BYTES 1417197568`, `tkv-test rc=0`.

> Lưu ý: nếu Kaggle yêu cầu xác thực GitHub khi clone, hãy dùng tài khoản GitHub
> của bạn hoặc tải file `.ipynb` + sửa dòng `git clone` trong cell 2 trỏ tới
> bản fork của bạn. Không cần quyền gì với tài khoản Kaggle của tác giả.

### Cell của notebook 1

| cell | nội dung |
| :--- | :--- |
| 1/3 | cài .NET 10 vào `/kaggle/working/dotnet` |
| 2/3 | clone repo `@main`, symlink `cudart/cublas/cuda/libc`, export blob nếu chưa có |
| 3/3 | `python benchmark/train_real.py <repo>` — torch 13 giá trị loss (cuối = sau 12 update), TKV 13 giá trị, quét lr |
| 4/3 | `python benchmark/test_trained.py` — CE train/held-out + sinh text |

### Cell của notebook 2 (TKV độc lập)

| cell | nội dung |
| :--- | :--- |
| 3/3 | `python benchmark/train_tkv_only.py <repo> 2e-4` — TKV train + tự lưu weight |
| 4/3 | `python benchmark/test_tkv_trained.py <path>` — chạy cho blob gốc và blob TKV để đối chiếu |

## Định dạng blob trọng số

`gpt2m_weights.bin` (và `tkv_trained_weights.bin`) là các float32 nối nhau:

```
emb[T*H]                 # wte[xb] + wpe, T=512, H=1024
ln_f.weight[H], ln_f.bias[H]
× 24 layer:
    q[H*H], k[H*H], v[H*H]      # HF c_attn.weight[:, 0:H / H:2H / 2H:3H]
    attn.c_proj.weight[H*H]
    mlp.c_fc.weight[H*F]
    mlp.c_proj.weight[F*H]
    ln_1.weight[H], ln_1.bias[H], ln_2.weight[H], ln_2.bias[H]
    attn.c_attn.bias[3H], attn.c_proj.bias[H]
    mlp.c_fc.bias[4H], mlp.c_proj.bias[H]
head = wte.T[H*V]
labels yb[T] (int32)
```

`tobytes(order="F")` nên mọi ma trận được đọc lại bằng
`reshape(rows, cols, order="F")`. **Không transpose** q/k/v/c_proj/c_fc/c_proj2
(HF Conv1D đã lưu `[input, output]`, đúng thứ tự cublas cần).

TKV tự lưu weight bằng cách khai báo `fwrite` trong `__tkv_extern_pinvoke__`
(libc.dll), copy device → buffer đệm 16 MB → ghi theo đúng layout trên.

## Kết quả test AI do TKV train

```
ORIG  (pretrained): CE train 3.6676 | CE held-out 4.0695
TKV   (đã train)  : CE train 0.1275 | CE held-out 8.1774
ROMEO: -> "What authority surfeits on would relieve you if they..."
```

CE held-out **cao hơn** baseline 2.7 nat → model đã memorize batch 512 token
lặp lại; loss < 1 không phải chất lượng ngôn ngữ thật. Không được công bố
"AI học tiếng Anh".

## Ghi chú

- Không có GPU/python local: mọi số liệu đều từ Kaggle T4.
- `187.8 ms/step` của C++ bridge là baseline lịch sử, **không** đưa vào bảng so sánh.
- Mọi kết quả đều kèm HEAD + timestamp; đẩy code trước khi chạy (`git push`).
- Hai notebook bản gốc vẫn nằm trong `demo/`; bản trong `benchmark/` là bản copy
  dùng cho hướng dẫn này.
