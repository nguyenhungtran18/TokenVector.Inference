"""Train DOC LAP bang TokenVector .tkv (khong goi PyTorch).

Pen file lr, chay ilgpt2_real10.exe qua dotnet, in trace loss + thoi gian.
TiKon tu luu trong so ra /kaggle/working/tkv_trained_weights.bin.
"""
import json
import os
import statistics as st
import subprocess
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/TokenVectorInfer"
EXE = BASE + "/cuda-backend/Release/cuda_backend/examples/ilgpt2_real10.exe"
DOTNET = "/kaggle/working/dotnet/dotnet"
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-4

cfg_rt = {"runtimeOptions": {"tfm": "net10.0",
          "framework": {"name": "Microsoft.NETCore.App", "version": "10.0.0"}}}
with open(os.path.join(os.path.dirname(EXE), "ilgpt2_real10.runtimeconfig.json"), "w") as f:
    json.dump(cfg_rt, f)
with open("/kaggle/working/tkv_lr.bin", "wb") as f:
    f.write(__import__("numpy").float32(LR).tobytes())

r = subprocess.run([DOTNET, EXE], env=dict(os.environ), capture_output=True,
                   text=True, timeout=2400)
lines = (r.stdout or "").splitlines()
tl = [float(l.split()[1]) for l in lines if l.startswith("LOSSF ")]
ms = [float(l.split()[1]) for l in lines if l.startswith("STEPMS ")]
sv = [l for l in lines if l.startswith("TKV SAVED BYTES")]
print("TKV-only rc=%d lr=%.0e" % (r.returncode, LR), flush=True)
if len(tl) >= 2:
    drops = [round(tl[i - 1] - tl[i], 4) for i in range(1, len(tl))]
    print("TKV-only trace (%d gia tri): " % len(tl)
          + " -> ".join("%.4f" % x for x in tl), flush=True)
    print("TKV-only drops: " + ", ".join("%.4f" % x for x in drops)
          + "  (so step tang: %d)" % sum(1 for x in drops if x < 0), flush=True)
if ms:
    print("TKV-only median %.1f ms/step" % st.median(ms), flush=True)
for l in sv:
    print(l, flush=True)
if r.returncode != 0 or not tl:
    print((r.stdout or "")[-2500:], flush=True)
    print((r.stderr or "")[:800], flush=True)
    sys.exit(1)
