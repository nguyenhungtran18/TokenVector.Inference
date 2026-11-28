# Benchmark cuoi cung: TokenVector vs PyTorch (GPT2-medium, Kaggle T4)

HEAD verify `6c10cad`, docs `3cdd9d7` — 2026-11-28. 12 update moi ben,
cung batch 512 token tinyshakespeare, cung nhiem vu `position t -> token t+1`.
Khong co row C++ bridge trong bang.

| implementation | weights | median ms/step | speedup | loss truoc -> sau 12 update | step tang |
| :--- | :--- | ---: | ---: | :--- | ---: |
| PyTorch eager, AdamW lr 5e-5 | gpt2-medium pretrained | 465.2 | 1.00x | 3.6676 -> **0.1457** | - |
| TokenVector .tkv, AdamW lr 2e-4 | gpt2-medium pretrained | 222.4 | **2.09x** | 3.6676 -> 0.1693 | **0** |

Chuoi loss TKV: `3.6676 -> 3.4786 -> 2.9517 -> 2.6590 -> 2.3124 -> 1.8646 ->
1.5026 -> 1.0932 -> 0.7609 -> 0.5588 -> 0.3653 -> 0.2512 -> 0.1693` (moi drop > 0).

**Chua dat yeu cau "loss TKV <= PyTorch"**: 0.1693 vs 0.1457 (chenh 0.0236 nat).
TKV thang toc do 2.09x va giam don dieu, nhung van thua loss.

## TKV train doc lap + tu luu weight

Khong chay PyTorch o buoc train. TKV ghi weight ra
`/kaggle/working/tkv_trained_weights.bin` (`TKV SAVED BYTES 1417197568`, rc=0),
roi nap lai vao HF de do CE / sinh text.

```
TKV-only: 3.6676 -> 0.1693, 0 step tang, 218.7 ms/step
ORIG  (baseline): CE train 3.6676 | CE held-out 4.0695
TKV   (da train): CE train 0.1275 | CE held-out 8.1774
ROMEO: -> "What authority surfeits on would relieve you if they..."
```

CE held-out cao hon baseline 2.7 nat -> **memorization** cua batch 512 token
lap lai, khong phai chat luong ngon ngu that. Khong duoc cong bo claim "AI hoc
tieng Anh".

## File chay lai

```
benchmark/export_gpt2m_weights.py   # tao blob + train/test split
benchmark/train_real.py             # PyTorch vs TokenVector, 12 update
benchmark/train_tkv_only.py         # chi TKV train + tu luu weight
benchmark/test_trained.py           # test model PyTorch
benchmark/test_tkv_trained.py       # test weight do TKV tu luu
```

Ghi chu: `187.8 ms/step` cua C++ bridge chi la baseline lich su, khong duoc
 dua vao bang so sanh. Moi so lieu tren deu tu Kaggle T4, Stop session truoc
khi doc output.
