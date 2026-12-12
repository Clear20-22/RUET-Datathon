# %% 1. setup: vLLM in its own venv (keeps the Kaggle torch untouched). Zero-shot holdout test of the big Qwen3-VL models:
#   Qwen3-VL-30B-A3B-Instruct AWQ (MoE, 3B active) and Qwen3-VL-32B-Instruct AWQ, tensor parallel over both T4s.
import subprocess, sys, os, time
!nvidia-smi
!df -h /tmp /kaggle/working | cat
VPY = "/tmp/vl/bin/python"
def sh(c):
    print("$", c, flush=True); return subprocess.run(c, shell=True).returncode
def vllm_ok():
    return sh(f'{VPY} -c "import torch, vllm, transformers; print(\'torch\', torch.__version__, torch.version.cuda, \'vllm\', vllm.__version__, \'transformers\', transformers.__version__); assert torch.cuda.is_available() and torch.cuda.device_count() == 2; torch.zeros(1).cuda()"') == 0
t = time.time()
sh(f"{sys.executable} -m pip install -q uv")
sh("uv venv -q /tmp/vl --python " + sys.executable)
ok = False
for spec in ["vllm", "vllm==0.11.2"]:  # latest first; older pin if the latest wheel's CUDA is too new for this driver
    if sh(f"uv pip install -q --python {VPY} '{spec}' pandas pillow pyarrow") == 0 and vllm_ok():
        ok = True; break
    print(f"--- {spec} not usable here, trying the next option", flush=True)
print(f"vLLM ready: {ok}  ({time.time() - t:.0f}s)")
assert ok

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile vllm_score.py
{{file:vllm_score.py}}

# %%
%%writefile kb.py
{{file:kb.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %% 3. inputs + runner. Each model run is retried with other attention backends if vLLM fails to start on the T4.
import glob, shutil
from huggingface_hub import snapshot_download
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
HOLD = glob.glob("/kaggle/input/**/ruet-lora-q3vl4b/holdout_ids.txt", recursive=True)[0]
KB = glob.glob("/kaggle/input/**/kb_leads.parquet", recursive=True)[0]
H = f"--split train --ids-file {HOLD}"
print("data", DATA, "\nholdout", HOLD, "\nkb", KB)

def fetch(repo):
    t, dst = time.time(), f"/tmp/{repo.split('/')[1]}"
    snapshot_download(repo, local_dir=dst, max_workers=16)
    print(f"{repo}: {sum(os.path.getsize(f) for f in glob.glob(dst + '/*')) / 1e9:.1f} GB in {time.time() - t:.0f}s", flush=True)
    return dst

def score(model, out, extra=""):
    for backend in ["", "TRITON_ATTN", "FLEX_ATTENTION", "XFORMERS"]:
        env = f"VLLM_ATTENTION_BACKEND={backend} " if backend else ""
        log = out.replace(".csv", f"{'_' + backend if backend else ''}.log")
        t = time.time()
        rc = sh(f"{env}{VPY} vllm_score.py --model {model} {H} {extra} --out {out} > {log} 2>&1")
        lines = open(log, errors="replace").read().replace("\r", "\n").splitlines()
        keep = [l for l in lines if any(k in l for k in ["loaded", "s/q", "ACCURACY", "warn", "Using", "backend", "Error", "error"])]
        print("\n".join(keep[-25:]))
        print(f"--> {out}: rc {rc}, {(time.time() - t) / 60:.1f} min", flush=True)
        if rc == 0:
            return True
        print("\n".join(lines[-40:]))
    return False

# %% 4. Qwen3-VL-30B-A3B AWQ (fast MoE): without and with the Wikipedia context
M30 = fetch("QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ")
score(M30, "ho_q3vl30ba3b.csv")
score(M30, "ho_q3vl30ba3b_kb.csv", f"--kb {KB}")
shutil.rmtree(M30, ignore_errors=True)

# %% 5. Qwen3-VL-32B AWQ (dense): without and with the Wikipedia context
M32 = fetch("QuantTrio/Qwen3-VL-32B-Instruct-AWQ")
score(M32, "ho_q3vl32b.csv")
score(M32, "ho_q3vl32b_kb.csv", f"--kb {KB}")

# %% 6. results (compare offline with 8B-LoRA 0.7030, LoRA-4B 0.6862 and the stacks)
import pandas as pd
for k in ["ho_q3vl30ba3b", "ho_q3vl30ba3b_kb", "ho_q3vl32b", "ho_q3vl32b_kb"]:
    if os.path.exists(f"{k}.csv"):
        d = pd.read_csv(f"{k}.csv").drop_duplicates("id")
        print(f"{k:20s} n={len(d)}  acc {(d.pred == d.answer).mean():.4f}")
        !python stack.py --data "{DATA}" --train-csvs {k}.csv 2>&1 | grep -E "STACK"
