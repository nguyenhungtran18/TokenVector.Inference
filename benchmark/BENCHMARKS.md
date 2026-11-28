# Benchmark / dieu tra: TokenVector vs PyTorch (GPT2-medium, Kaggle T4)

HEAD verify cuoi `285ed5a` — 2026-11-28. 12 update moi ben, cung mot batch
512 token tinyshakespeare, cung mot nhiem vu `position t -> token t+1`.
Khong co row C++ bridge trong bang.

## Ket qua moi nhat (da xac minh)

| implementation | weights | median ms/step | speedup | loss truoc -> sau 12 update | step tang |
| :--- | :--- | ---: | ---: | :--- | ---: |
| PyTorch eager, AdamW lr 5e-5, all params | gpt2-medium pretrained | 465.2 | 1.00x | 3.6676 -> **0.1457** | - |
| TokenVector .tkv, AdamW lr 2e-4 constant | gpt2-medium pretrained | 222.4 | **2.09x** | 3.6676 -> 0.1693 | **0** |

Chuoi loss TKV (lr 2e-4, 13 gia tri = truoc update + sau moi update):
`3.6676 -> 3.4786 -> 2.9517 -> 2.6590 -> 2.3124 -> 1.8646 -> 1.5026 ->
1.0932 -> 0.7609 -> 0.5588 -> 0.3653 -> 0.2512 -> 0.1693` — moi drop > 0.

**Chua dat yeu cau "loss TKV <= PyTorch"**: 0.1693 vs 0.1457 (chenh 0.0236
nat). TKV thang toc do 2.09x va giam don dieu, nhung van thua loss. Khong
duoc phep cong bo nguoc lai. (Lan truoc: 451.0 vs 219.3 ms = 2.06x, cung loss.)

`187.8 ms/step` cua C++ bridge la baseline lich su, chi tham chieu; khong
xuat hien trong bang so sanh.

## cac buoc da xac minh

1. **Exporter (root cause lon nhat)**: `qkv[:,0:H].T` va
   `attn.c_proj.weight.T` ghi ra `W^T`, trong khi cublas GEMM can `B[i,o]=W[i,o]`.
   Toan bo khoi attention dung sai trong so pretrained. Da bo `.T`.
   Kiem tra truc tiep tue blob: q/k/v/c_proj/c_fc/mlp_proj/head
   `maxerr=0.000e+00` (7/7 OK).
2. **Forward khop chinh xac**: torch step0 `3.6676`, TKV step1 `3.6676`
   (4 chu so thap phan). Truoc khi sua exporter la `9.0423` vs `8.7249`.
3. **Backward**: sua dW `attn.c_proj` ghi vao buffer dung chung `gWo` thay vi
   `AGo[ll]`; bias AdamW cap nhat ngay trong vong lap de moi lop dung gradient
   cua chinh no; buffer rieng cho `ln_f` (khong giay mau buffer cua lop cuoi).
4. **Gradient subnormal**: `dL/dlogits ~ 1e-6` nam sau vung subnormal fp16
   (~6e-8/step), nhan 1024x trong `loss_dx`. AdamW scale-invariant nen
   khong doi buoc cap nhat. Ket qua: loss 2.70 (`lr 2e-4` co warmup) -> 0.1693
   (constant lr), va khong con step nao tang.

## chan doan gradient con lai (step 1, HEAD 4c9e952)

So sanh 32 diem bang hook PyTorch vs dump trong .tkv:

| dai luong | corr |
| :--- | ---: |
| dL/dlogits @ Wh (dau vao ln_f) | +1.00000 |
| dL/d(hidden cuoi) sau ln_bwd | +0.99999 |
| gQ layer 23 | +0.99999 |
| gDX / gY1 layer 23 | +0.99999 / +0.99993 |
| gQ layer 16 / 8 / 0 | +0.733 / +0.420 / +0.223 |
| dWq layer 0 (256 phan tu) | +0.195 |

Loi nam o sai so tich luy qua cac block (khoi 23 dung, suy dan dan ve layer 0),
nhieu kha nang do cast fp16 o cac GEMM backward. Forward va 2 block dau
khong co loi. Day la ly do loss khong the san bang PyTorch hoan toan.

## Test noi dung da train (PyTorch, HEAD 5e00a4a)

```
BASELINE pretrained held-out CE = 4.0695
CE loss train batch   = 0.0466      (sau 14 update cua PyTorch)
CE loss held-out      = 6.7884      (CAO HON baseline 4.0695)
PROMPT 'ROMEO: ' -> van la Shakespeare, nhung lap tu "I know not"
```

Loss duoi 1 tren cungmot batch 512 token lap lai = **memorization**, khong
phai chat luong ngon ngu that. Held-out CAO HON pretrained 2.72 nat -> model
da overfit batch train; khong duoc xay dung claim "AI hoc tieng Anh".

## TKV train DOC LAP + tu luu weight (HEAD 6c10cad)

Nhan dinh cu "khong luu duoc weight vi thieu c_fwrite" la **SAI**. `fwrite` duoc
khai bao truc tiep trong `__tkv_extern_pinvoke__` (libc.dll) va chay tot. Cac
lan segfault truoc do do **bug `hg = loss_init()` ghi de pointer blob 1.4GB**
(dong ~1407) va sau do do parser test sai offset ln_f (bo qua 2H float).

Notebook `demo/KAGGLE_TKV_INDEPENDENT_2026-11-28.ipynb` (khong chay PyTorch
o buoc train) cho:

```
TKV-only rc=0 lr=2e-04
trace: 3.6676 ... 0.1693  (0 step tang, median 218.7 ms/step)
TKV SAVED BYTES 1417197568   (khop exact kich thuoc blob)

ORIG  (baseline): CE train 3.6676 | CE held-out 4.0695
TKV   (da train): CE train 0.1275 | CE held-out 8.1774
  ROMEO: -> "What authority surfeits on would relieve you if they..."
```

Trong so do TKV tu luu load lai duoc vao HF va sinh Shakespeare lien mach.
CE held-out 8.1774 CAO HON baseline 4.0695 -> overfit batch 512 token,
giong ket luan cua PyTorch (memorization, khong phai hoc ngon ngu that).

## Ghi chu

- Step 3 cua notebook chinh van test model PyTorch (`trained_gpt2m.pt`);
  notebook doc lap test model do TKV tu luu (`tkv_trained_weights.bin`).
- Khong co GPU/python local; moi so lieu tren deu tu Kaggle T4, Stop session
  truoc khi doc output theo yeu cau quota.
- Cac lan chay cu (loss 8.72 -> 6.37, 1.45, 0.3427) dung exporter/gradient sai
  va khong con dai dien cho ket qua hien tai.
