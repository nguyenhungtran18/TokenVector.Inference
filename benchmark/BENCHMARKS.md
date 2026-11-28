# Final benchmark: TokenVector vs PyTorch (GPT2-medium, Kaggle T4)

Verified HEAD `6c10cad`, docs `3cdd9d7` — 2026-11-28. 12 updates per side,
same batch of 512 tokens from tinyshakespeare, same task `position t -> token t+1`.
No C++ bridge row in the table.

| implementation | weights | median ms/step | speedup | loss before -> after 12 updates | increasing steps |
| :--- | :--- | ---: | ---: | :--- | ---: |
| PyTorch eager, AdamW lr 5e-5 | gpt2-medium pretrained | 465.2 | 1.00x | 3.6676 -> **0.1457** | - |
| TokenVector .tkv, AdamW lr 2e-4 | gpt2-medium pretrained | 222.4 | **2.09x** | 3.6676 -> 0.1693 | **0** |

TKV loss trace: `3.6676 -> 3.4786 -> 2.9517 -> 2.6590 -> 2.3124 -> 1.8646 ->
1.5026 -> 1.0932 -> 0.7609 -> 0.5588 -> 0.3653 -> 0.2512 -> 0.1693` (every drop > 0).

TKV is 2.09x faster and decreases loss monotonically, but still has a higher
final loss.

## Independent TKV training + self-saved weights

No PyTorch in the training step. TKV writes the weights to
`/kaggle/working/tkv_trained_weights.bin` (`TKV SAVED BYTES 1417197568`, rc=0),
then reloads them into HF to measure CE and generate text.

```
TKV-only: 3.6676 -> 0.1693, 0 increasing steps, 218.7 ms/step
ORIG  (baseline): CE train 3.6676 | CE held-out 4.0695
TKV   (trained) : CE train 0.1275 | CE held-out 8.1774
ROMEO: -> "What authority surfeits on would relieve you if they..."
```

Held-out CE is 2.7 nats above baseline -> **memorization** of the repeated
512-token batch, not real language quality. Do not claim "the AI learned English".

## Files to rerun

```
benchmark/export_gpt2m_weights.py   # build blob + train/test split
benchmark/train_real.py             # PyTorch vs TokenVector, 12 updates
benchmark/train_tkv_only.py         # TKV only + self-saved weights
benchmark/test_trained.py           # test the PyTorch model
benchmark/test_tkv_trained.py       # test the weights saved by TKV
```
