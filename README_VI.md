# 🚀 TokenVector.Inference: Runtime Deep Learning & Engine huấn luyện viết thuần `.tkv`

## Cap nhat 2026-11-20 - Hieu nang GPU full-step

- GPU full-step GPT-2 124M (mot native call `TkvFullStep124m`): **40,0 ms/step @seq1024**
  so voi PyTorch GPT-2 eager **289,1 ms** -> **nhanh hon ~7,2 lan**.
  Cung phien: **212,6 ms @seq2048** so voi **599,5 ms** -> **~2,8 lan**.
- Duong CPU native giay nguyen (loss EXACT 25,454); so lieu GPU la waiver da ghi nhan.
- Ca hai ben deu do GPU time that: repo dung `CUDA_LAUNCH_BLOCKING=1`, torch dung
  `torch.cuda.synchronize()`.
- Huong dan chay lai va cac luu y: `docs/BENCHMARK_GUIDE.md` (va ban VI).
- Lich su phat trien repo: `docs/DEVELOPMENT_HISTORY.md`.


[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Language: TokenVector .tkv](https://img.shields.io/badge/Language-TokenVector%20.tkv-blue.svg)](https://github.com/nguyenhungtran18/TokenVector)
[![Compiler: tkvc](https://img.shields.io/badge/Compiler-tkvc--tv-orange.svg)](https://github.com/nguyenhungtran18/TokenVector)

<img src="assets/tokenvector-logo.png" alt="TokenVector logo" width="96" height="96">

**TokenVector.Inference** là runtime deep learning viết bằng **TokenVector
(`.tkv`)** — inference (tối ưu graph, quantization, micro-serving) **và**
engine huấn luyện GPT-2 124M có thời gian một bước ngang PyTorch (đo
2026-11-11, xem bên dưới). Xem bản tiếng Anh: `README.md`.

> **Trạng thái hiện tại, kiểm chứng 2026-11-11:**
> - Full train step GPT-2 124M @seq1024: **4016 ms** so với PyTorch
>   2.14.0+cpu (cùng phiên, 14 luồng) **4061.1 ms** → **0.989×**, loss
>   **EXACT** (`10.760399`), `gate_f32.sh` **135/135**, `trainer_tests`
>   **15/15**, `gpt2_full_tests` **33/33**. Chi tiết: `benchmark/BENCHMARKS.md`.
> - Nguồn là `.tkv`; pipeline tối ưu sinh IL P/Invoke thư viện native SIMD
>   (`tkv_simd_native.dll`, build bởi repo compiler) cho các kernel nóng.
>   Đường CPU là đường được hỗ trợ.
> - Còn lại: seq8/seq256 vẫn chậm hơn torch một chút (1.067×/1.027×);
>   working set ~7.2 GB @seq1024; mode-1 đo dao động — dùng mode-2 (phân rã
>   5 pha) khi ra quyết định.
>
> `docs/internal/HANDOFF.md` là nhật ký kỹ thuật (append-only). Mọi lỗ hổng đã biết —
> và mọi lần đo sai trên đường đi — đều được ghi ở đó.

## Cái gì đã có

| Hạng mục | Trạng thái |
|---|---|
| Inference runtime (graph, PTQ INT8/FP8, ONNX reader, batcher) | Chạy được, có test; xem `docs/TEST_REPORT_VI.md` |
| Huấn luyện GPT-2 124M (fwd/bwd/AdamW/clip/checkpoint) | Chạy được; xem `benchmark/BENCHMARKS.md` |
| Kernel native SIMD (GEMM, fused bwd, AdamW) | Ship qua repo compiler (`tkv_simd_native.dll`) |
| GPU full-step (T4) | **7.2× nhanh hơn eager torch @seq1024** (40.0 vs 289.1 ms); đường CPU giữ nguyên |
| Trainer GPT2-medium trọng số thật (16-head, CUDA/cuBLAS + PTX, không C++/torch) | 2.09× so với eager torch sau 12 update; tự lưu trọng số; xem `benchmark/README.md` |

> **Xác minh mới nhất (Kaggle T4, HEAD `f68a206`, 2026-11-28):**
> - GPT2-medium, 12 update mỗi bên: PyTorch eager `465.2 ms/step`, loss `0.1457`;
>   TokenVector `.tkv` `222.4 ms/step` (**2.09×**), loss `0.1693`, 0 bước tăng.
>   **Loss TKV vẫn cao hơn 0.0236 nat** — chưa đạt yêu cầu `TKV ≤ PyTorch`.
> - TKV tự lưu trọng số (`fwrite` qua P/Invoke) rồi load lại để đo CE / sinh text:
>   train `0.1275`, held-out `8.1774` (baseline `4.0695`) → memorize batch lặp,
>   không phải học ngôn ngữ thật.

## Yêu cầu

- **Compiler TokenVector**, bản self-host hiện hành (ở đây gọi là `$tkvc`).
  Bản tham chiếu: `D:\TokenVector\Release\dist\tkvc-tv.exe`.
- **.NET 10 runtime** để chạy exe đã biên dịch. `tkvc-tv` **không** sinh
  `.runtimeconfig.json` cạnh output — thiếu nó sẽ báo
  `hostpolicy.dll not found`. Tạo một file:

  ```json
  {"runtimeOptions":{"tfm":"net10.0","framework":{"name":"Microsoft.NETCore.App","version":"10.0.0"}}}
  ```

  (chi tiết: `benchmark/README.md`).

## Bố cục repo

```
src/            Nguồn .tkv (engine)
  runtime/     graph runtime, session, arena, SIMD matmul (.tkv)
  training/    autograd, AdamW/clip, GPT-2 124M reference (.tkv)
  tests/       gate suites (fixtures không commit; xem dưới)
  tools/       CLI, trainer demo
tools/         Công cụ kiểm chứng phía host: gate_f32.sh (135/135), run_cases.ps1,
               verify_*.ps1 (parity), sinh fixture (gen_*.py)
benchmark/     final benchmark: scripts + notebooks + README.md guide
docs/          user-facing docs; docs/internal/ = dev logs
packaging/     Đóng gói NuGet (TokenVector.Inference.nuspec, pack.ps1) — build bằng packaging/pack.ps1
demo/          2 notebook Kaggle: benchmark + train/test TKV doc lap (xem benchmark/README.md)
benchmark/README.md  huong dan benchmark (EN/VI)
benchmark/BENCHMARKS.md  Nhật ký benchmark chính 
docs/internal/HANDOFF.md     Nhật ký kỹ thuật (append-only)
```

Fixture parity GPT-2 124M (~2.3 GB) **không nằm trong git**; sinh lại bằng
`python tools/gen_gpt2_fixture.py` (xem `docs/internal/handoff-gpt2-124m-fixture-design.md`).

## Bắt đầu nhanh

```powershell
$tkvc = "D:\TokenVector\Release\dist\tkvc-tv.exe"

# Inference quickstart (graph -> session -> một forward pass)
& $tkvc src/examples/quickstart.tkv benchmark/quickstart.exe main
Set-Content benchmark/quickstart.runtimeconfig.json '{"runtimeOptions":{"tfm":"net10.0","framework":{"name":"Microsoft.NETCore.App","version":"10.0.0"}}}'
dotnet benchmark/quickstart.exe      # in ra: Y[0] = 2.25  /  quickstart: OK
```

API theo dạng graph; không có `src.inference.load_onnx()` cũng như `NDArray`.
Xem `USER_GUIDE_VI.md` cho hướng dẫn API và `docs/TOKENVECTOR_SYNTAX_SPEC_VI.md`
cho các quy tắc ngôn ngữ hay cắn (hằng số cấp module không import được;
`__init__` của record bị bỏ qua; `TkvInt` …).

## Build & test

```powershell
$tkvc = "D:\TokenVector\Release\dist\tkvc-tv.exe"

# Hai suite inference (mỗi case chạy trong một process riêng)
powershell -File tools\run_cases.ps1 -Compiler $tkvc

# Cổng f32, 10 suite, 135 assert
bash tools/gate_f32.sh

# Cổng trainer (MLP, AdamW vs reference PyTorch): kỳ vọng 15/15
& $tkvc src/tests/trainer_tests.tkv benchmark\trainer_tests.exe main
dotnet benchmark\trainer_tests.exe
```

## Benchmark vs PyTorch

Xem `benchmark/README.md` de chay lai (Kaggle T4, GPT2-medium, 12 update):

```powershell
python benchmark/train_real.py <repo>        # PyTorch vs TokenVector
python benchmark/train_tkv_only.py <repo> 2e-4  # chi TKV + tu luu weight
python benchmark/test_trained.py             # test model PyTorch
python benchmark/test_tkv_trained.py         # test weight do TKV luu
```
## Bản đồ tài liệu

- `docs/internal/HANDOFF.md` — nhật ký kỹ thuật, mọi điều tra và ngõ cụt
- `USER_GUIDE_VI.md` — hướng dẫn API
- `docs/TOKENVECTOR_SYNTAX_SPEC_VI.md` — quy tắc cú pháp ngôn ngữ
- `docs/numerics-contract.md` — hợp đồng số học fp32 (cái gì bit-exact với PyTorch, cái gì không)
- `docs/internal/COMPILER_TEAM_REQUEST*.md` — các request gửi compiler team (#1–#14)
- `RELEASE_NOTES_VI.md` — lịch sử release
- `docs/internal/ROADMAP_TRAIN.md` — lộ trình huấn luyện (chiến dịch đã hoàn thành)

## Hệ sinh thái

**TokenVector** là hệ sinh thái AI/HPC thế hệ mới xây trên ngôn ngữ `.tkv`
và compiler `tkvc`:

- [`TokenVector`](https://github.com/nguyenhungtran18/TokenVector) — ngôn ngữ & compiler
- [`TokenVector.Numerics`](https://github.com/nguyenhungtran18/TokenVector.Numerics) — NDArray / đại số tuyến tính
- [`TokenVector.Vision`](https://github.com/nguyenhungtran18/TokenVector.Vision) — vision 2D & 3D
- [`TokenVector.Text`](https://github.com/nguyenhungtran18/TokenVector.Text) — tokenization, embeddings, tiền xử lý LLM
- [`TokenVector.Data`](https://github.com/nguyenhungtran18/TokenVector.Data) — pipeline dữ liệu double-buffer
- **TokenVector.Inference** — repo này: runtime inference + huấn luyện GPT-2 124M