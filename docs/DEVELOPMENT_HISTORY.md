# Lịch sử phát triển repo TokenVector.Inference

Tài liệu tóm tắt các mốc phát triển theo trình tự thời gian. Số liệu đều đã được
đo tại thời điểm ghi; chi tiết gốc (có cả ngõ cụt) nằm trong
`docs/internal/HANDOFF.md` (nhật ký kỹ thuật) và `benchmark/BENCHMARKS.md`.
Repo hiện có **828 commit**, HEAD cuối `e00c101` (2026-11-28).

## 1. Khởi tạo & engine thuần .tkv (2026-09)

| mốc | nội dung |
| :--- | :--- |
| 2026-09-13 | `145a79d` — release v1.0.0: runtime inference viết hoàn toàn bằng TokenVector (`.tkv`), không C#, không Python trong đường chạy. |
| 2026-09-24 | Đổi `.tv` → `.tkv`, bỏ bề mặt C#/Python; mở rộng từ 39 → 47 module, đạt parity chức năng với các đối thủ so sánh. |
| 2026-09-26 | Sửa arena allocator, int4 scale, codec FP8/FP16; loại bỏ cấu trúc list-repeat không biên dịch được. |

## 2. Compiler self-host & parity CPU (2026-10)

- Xây và tự lưu trữ compiler `tkvc-tv.exe`; vòng lặp `IL_IDENTICAL` chứng minh
  compiler tự biên dịch được chính nó.
- Gate số học `gate_f32` đạt **135/135**; trainer gate **15/15**; thiết lập
  hợp đồng sai số (`docs/numerics-contract.md`): bit-exact trong nội bộ,
  sai 1–3 ulp khi so với PyTorch.
- Các kế hoạch parity/beat-PyTorch giai đoạn này là tài liệu lịch sử
  (đã dọn khỏi repo ở bước dọn cuối).

## 3. Parity GPT-2 124M trên CPU — v1.0.1 (2026-11-11)

- Full train step @seq1024: **4016 ms** vs PyTorch 2.14.0+cpu **4061.1 ms**
  cùng phiên → **0.989×**, loss **EXACT**, gate 135/135.
- Đóng gói `TokenVector.Inference` v1.0.1, release notes song ngữ.

## 4. Cross-platform & GPU bridge — v1.0.2 (2026-11-12 → 11-20)

- 11-12: chạy `.tkv` trên Linux/Colab, demo Train AI; cài .NET 10, thiết lập
  `LD_LIBRARY_PATH` cho cublas.
- 11-13 → 11-17: đo A/B xen kẽ 3 vòng, dùng ATen bridge cho Linear/SDPA/LN;
  lần lượt tối ưu LM-head backward, LN backward, pinned staging. GPU bridge
  từ 7.9 s → 3.3 s; phát hiện và sửa segfault do `host()` memcpy trên CUDA ptr.
- 11-18 → 11-20: GPU-resident full step (một lần gọi native, bỏ copyback),
  sửa int64 ids OOB / `MissingMethodException`, đo steady-state 3 lần.
- **11-20 (v1.0.2)**: @seq1024 **40.0 ms** vs torch eager **289.1 ms** (~7.2×);
  @seq2048 **212.6 ms** vs **599.5 ms** (~2.8×). Cùng lúc bắt đầu fine-tune
  GPT2-medium 355M trên Tiny Shakespeare; sửa HF Conv1D layout (kh transpose),
  label shift và wte/wpe padding.

## 5. Kernel CUDA sinh từ .tkv, bit-exact (2026-11-21 → 11-22)

- Thay 5 kernel native C bằng kernel do compiler sinh từ `.tkv`, đạt bit-exact
  (diff=0 sau khi sửa thứ tự tích lũy); loss `25.45386` giữ nguyên.
- Mở rộng lần lượt BiasAddRows, BiasGrad, GeluErfFwd/Bwd, MergeHbHead,
  SoftmaxCausalFwd/Bwd, EmbedBwd, LayernormFwd/Bwd, LinearDx, 7 kernel Flash
  → **14 + 7 + 2 kernel thuần .tkv**, tất cả thay auto-glue C.
- 11-22: sửa LR `0.05 → 6e-4`, loss `10.76 → 2.40` trong 20 bước (trước đó nổ
  lên 25.45). Kết luận: gap loss là do implementation, không phải init.

## 6. Generated GPU bridge → đường IL-only (2026-11-23 → 11-26)

- 11-23: bridge GPU sinh từ TokenVector chạy被, **2.36×** nhanh hơn torch
  (ADAMW_PATH=1), nhưng vẫn cần C++.
- 11-24: chuyển sang **IL-only** — CUDA/cuBLAS gọi thẳng từ IL qua P/Invoke,
  PTX inline dưới dạng `b"..."`, .NET 10 thay mono. Xác minh từng kernel:
  saxpy, sgemm, PTX launch, LN/softmax, SDPA causal, loss device, AdamW.
- 11-25: full GPU step IL-only chạy trên Kaggle T4, loss sai `1.4e-7`,
  gradient W1/W2 ~`1e-7`. Sửa các lỗi inf/NaN: đọc vùng heap chưa khởi tạo
  của tam giác trên softmax (`hP`), đường weight-grad, init degenerate head.
- 11-26: xác minh block forward → block backward (16 gradient ≤ `1.1e-5`),
  train 1 lớp (`2.82 → 2.00`), 2 lớp, sau đó cấu hình GPT2-medium NL-layer
  chạy sạch. Ghi nhận baseline IL-only `6421.85 ms/step` (host-heavy).

## 7. Ghép CUDA trainer vào repo — v1.0.3 (2026-11-27)

- Merge trainer CUDA đã dọn, đóng gói **v1.0.3**; đưa `tkvc-tv.exe` và các exe
  đã verify vào repo (git add -f).
- Random-init: **7853 → 176 ms/step** (10 bước AdamW ổn định), nhanh hơn
  baseline bridge lịch sử **187.8 ms/step**. Các thử nghiệm fp16 shadow, fused
  attention, CUDA graph không cải thiện → ghi nhận trung thực, giữ lại 176 ms.
- Thêm attention 16-head dùng **batched GEMM** (số launch không tăng theo số
  head), real-weight loader/exporter, chia notebook thành load → train → test.
- Ghi rõ: mọi kết quả kèm HEAD + timestamp; Stop session trước khi đọc output;
  bảng benchmark **không có hàng C++ bridge**.

## 8. Trọng số thật & sửa backward (2026-11-28)

Chuỗi điều tra dài nhất của repo, theo thứ tự phát hiện:

1. **Exporter transpose sai** `c_attn` / `attn.c_proj` (`W^T`) → toàn bộ attention
   dùng sai trọng số pretrained. Forward TKV `8.7249` vs torch `9.0423`.
   Bỏ `.T` → hai bên **khớp chính xác `3.6676`**. Kiểm tra 7 tensor blob
   `maxerr = 0`.
2. **Backward**: `dW_attn.c_proj` ghi vào buffer dùng chung thay vì `AGo[ll]`;
   gradient bias dùng chung cho 24 tầng; buffer `ln_f` giày mau buffer tầng cuối.
   Sửa xong, gradient layer 23 khớp `0.99999`, nhưng vẫn suy giảm dần về layer 0
   (`gQ corr 0.733 → 0.420 → 0.223`) do sai số tích lũy qua GEMM fp16 — lỗi còn lại.
3. **Gradient subnormal**: `dL/dlogits ~ 1e-6` nằm dưới ngưỡng fp16 → nhân 1024×
   trong `loss_dx` (AdamW scale-invariant). TKV giảm loss **monotone, 0 bước tăng**.
4. **Tự lưu trọng số**: khai báo `fwrite` qua P/Invoke (libc). Các lần segfault
   do `hg = loss_init()` ghi đè pointer blob 1.4 GB; sửa xong
   `TKV SAVED BYTES 1417197568`. Script test ban đầu đọc sai offset `ln_f`
   (bỏ 2H float) → CE báo 12.2; sửa lại → kết quả thật.
5. **Benchmark cuối (12 update)**: PyTorch `465.2 ms`, `0.1457`; TKV `222.4 ms`,
   `0.1693`, **2.09×**, 0 bước tăng. Vẫn **chưa đạt** yêu cầu loss TKV ≤ PyTorch.
6. **TKV train độc lập + test AI**: CE train `0.1275`, held-out `8.1774`
   (baseline pretrained `4.0695`) → memorize batch lặp, không phải học ngôn ngữ.

## 9. Dọn repo (cuối 2026-11-28)

- `benchmark/`: chỉ giữ pipeline cuối (7 file + 2 notebook + guide), xoá các bản
  benchmark/probe/log cũ.
- `cuda-backend/`: dàn phẳng `Release/*` lên root, xoá 109 file test ngôn ngữ
  không liên quan, 11 file IL trung gian; giữ 30 file (tkv/exe/helper/compiler).
- `demo/`: chỉ giữ 2 notebook hiện hành; xoá 162 notebook debug + 9 artifact.
- `docs/`: 7 file user-facing ở root, 42 file dev log chuyển sang `docs/internal/`,
  11 file kế hoạch cũ trong `docs/archive/` bị xoá; cập nhật mọi path và exclude
  trong nuspec.

## Trạng thái hiện tại

| hạng mục | trạng thái |
| :--- | :--- |
| Runtime inference `.tkv` | chạy được, `TEST_REPORT.md`, gate 135/135 |
| Full step GPT2-medium | PyTorch vs TKV 2.09× nhanh hơn, loss còn cao hơn 0.0236 nat |
| Tự lưu weight / test AI | OK (`tkv_trained_weights.bin`) |
| Held-out | overfit (memorization), không công bố "AI học tiếng Anh" |
| Package | v1.0.3, chưa push nuget.org |

Chi tiết chạy lại: `benchmark/README.md`. Nhật ký đầy đủ: `docs/internal/HANDOFF.md`.
