"""Test AI do CHINH TKV train va tu luu (khong dung file .pt cua PyTorch).

Doc /kaggle/working/tkv_trained_weights.bin do ilgpt2_real10.tkv ghi ra,
nap vao model HF de do CE va sinh text. PyTorch chi lam "trinh doc" - khong
tham gia train. wte/wpe duoc lay lai tu pretrained vi TKV frozen chung.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as tnf
from transformers import AutoModelForCausalLM, GPT2Config

NL, H, NH, V, T, F = 24, 1024, 16, 50257, 512, 4096
BLOB = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/tkv_trained_weights.bin"
cfg = GPT2Config(n_layer=NL, n_head=NH, n_embd=H, n_positions=1024,
                 vocab_size=V, layer_norm_epsilon=1e-6,
                 resid_pdrop=0.0, attn_pdrop=0.0, embd_pdrop=0.0)

raw = np.fromfile(BLOB, dtype=np.float32)
lsz = 4 * H * H + H * F + F * H + 13 * H
print("TKV BLOB floats=%d (expect %d)" %
      (raw.size, T * H + 2 * H + NL * lsz + H * V + T), flush=True)

# so sanh voi blob goc de tim doan bi ghi sai
orig = np.fromfile("/kaggle/working/gpt2m_weights.bin", dtype=np.float32)
print("CHECK emb  maxerr %.3e" % np.abs(raw[:T * H] - orig[:T * H]).max(), flush=True)
print("CHECK ln_f maxerr %.3e" % np.abs(raw[T * H:T * H + 2 * H] -
                                      orig[T * H:T * H + 2 * H]).max(), flush=True)
ln0 = T * H + 2 * H + 4 * H * H + H * F + F * H
print("CHECK ln_1/2 maxerr %.3e" % np.abs(raw[ln0:ln0 + 4 * H] -
                                        orig[ln0:ln0 + 4 * H]).max(), flush=True)
hoff = T * H + 2 * H + NL * lsz
print("CHECK head maxerr %.3e" % np.abs(raw[hoff:hoff + 100] -
                                      orig[hoff:hoff + 100]).max(), flush=True)
o0 = T * H + 2 * H
q_new = raw[o0:o0 + H * H].reshape(H, H, order="F")
q_old = orig[o0:o0 + H * H].reshape(H, H, order="F")
print("CHECK wq_old std %.3e  wq_new std %.3e  maxerr %.3e" %
      (q_old.std(), q_new.std(), np.abs(q_new - q_old).max()), flush=True)
del orig

sd = {}
o = T * H        # blob: emb[T*H] roi ln_f.weight, ln_f.bias
sd["transformer.ln_f.weight"] = torch.from_numpy(raw[o:o + H].copy()); o += H
sd["transformer.ln_f.bias"] = torch.from_numpy(raw[o:o + H].copy()); o += H
for i in range(NL):
    p = "transformer.h.%d." % i
    qkv = np.empty((H, 3 * H), dtype=np.float32)
    for j in range(3):
        qkv[:, j * H:(j + 1) * H] = raw[o:o + H * H].reshape(H, H, order="F")
        o += H * H
    sd[p + "attn.c_attn.weight"] = torch.from_numpy(qkv)
    sd[p + "attn.c_proj.weight"] = torch.from_numpy(raw[o:o + H * H].reshape(H, H, order="F").copy()); o += H * H
    sd[p + "mlp.c_fc.weight"] = torch.from_numpy(raw[o:o + H * F].reshape(H, F, order="F").copy()); o += H * F
    sd[p + "mlp.c_proj.weight"] = torch.from_numpy(raw[o:o + F * H].reshape(F, H, order="F").copy()); o += F * H
    for nm in ("ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"):
        sd[p + nm] = torch.from_numpy(raw[o:o + H].copy()); o += H
    sd[p + "attn.c_attn.bias"] = torch.from_numpy(raw[o:o + 3 * H].copy()); o += 3 * H
    sd[p + "attn.c_proj.bias"] = torch.from_numpy(raw[o:o + H].copy()); o += H
    sd[p + "mlp.c_fc.bias"] = torch.from_numpy(raw[o:o + 4 * H].copy()); o += 4 * H
    sd[p + "mlp.c_proj.bias"] = torch.from_numpy(raw[o:o + H].copy()); o += H

hoff = T * H + 2 * H + NL * lsz
wte = raw[hoff:hoff + H * V].reshape(H, V, order="F").T.copy()   # [V,H]
sd["transformer.wte.weight"] = torch.from_numpy(wte)
sd["lm_head.weight"] = torch.from_numpy(wte.copy())

model = AutoModelForCausalLM.from_pretrained("gpt2-medium", config=cfg).to("cuda").eval()
# wpe khong nam trong blob (blob chua emb = wte[xb]+wpe) -> lay tu pretrained
sd["transformer.wpe.weight"] = model.state_dict()["transformer.wpe.weight"]
ref = model.state_dict()
diffs = []
for k in sd:
    if k in ref and sd[k].shape == ref[k].shape:
        e = float((sd[k].float().cpu() - ref[k].float().cpu()).abs().max())
        diffs.append((e, k))
diffs.sort(reverse=True)
print("TOP DIFF vs pretrained: " + ", ".join("%s=%.2e" % (k, e) for e, k in diffs[:12]), flush=True)
model.load_state_dict(sd)

d = np.load("/kaggle/working/gpt2m_ids.npz")
xb, yb = d["xb"], d["yb"]
xt, yt = d["xt"], d["yt"]
xi = torch.from_numpy(xb.astype(np.int64)).unsqueeze(0).cuda()
yi = torch.from_numpy(yb.astype(np.int64)).unsqueeze(0).cuda()
xte = torch.from_numpy(xt.astype(np.int64)).unsqueeze(0).cuda()
yte = torch.from_numpy(yt.astype(np.int64)).unsqueeze(0).cuda()


def loss_of(x, y):
    with torch.no_grad():
        return float(tnf.cross_entropy(model(input_ids=x).logits[0], y[0]))


def ce_of(x, y):
    with torch.no_grad():
        return float(tnf.cross_entropy(model(input_ids=x).logits[0], y[0]))


print("TEST TKV-TRAINED AI", flush=True)
print("CE train batch (TKV 12 update) = %.4f" % loss_of(xi, yi), flush=True)
print("CE held-out     (TKV 12 update) = %.4f" % loss_of(xte, yte), flush=True)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
for prompt in ("ROMEO: ", "FIRST CITIZEN: ", "HAMLET: "):
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=32, do_sample=False,
                             pad_token_id=50256)
    print("PROMPT %-18s -> %s" % (repr(prompt), tok.decode(out[0].tolist()).replace("\n", " | ")), flush=True)
