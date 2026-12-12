# %% 1. setup (internet on): same transformers stack as our LoRA training, so a model that scores here can also be fine-tuned.
# Zero-shot holdout screening, round 2 (transformers, fp16, split over both T4s): Qwen3.5-9B, Gemma-4-12B, Qwen3.5-4B.
# (Round 1 with vLLM: Qwen3.5 needs a flashinfer JIT build that fails on Kaggle; Gemma-4-12B ran out of KV-cache memory.)
import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.26.0", "accelerate==1.16.0",
                "huggingface_hub==2.6.0", "peft==0.21.2"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["USE_HUB_KERNELS"] = "0"
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %% 3. run: one model at a time over both GPUs (device_map auto); failures are logged and skipped
import glob, time, shutil
from huggingface_hub import snapshot_download
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
HOLD = glob.glob("/kaggle/input/**/ruet-lora-q3vl4b/holdout_ids.txt", recursive=True)[0]
MODELS = [("Qwen/Qwen3.5-9B", "q35_9b"), ("google/gemma-4-12B-it", "g4_12b"), ("Qwen/Qwen3.5-4B", "q35_4b")]
for repo, tag in MODELS:
    t, dst = time.time(), f"/tmp/{repo.split('/')[1]}"
    try:
        snapshot_download(repo, local_dir=dst, max_workers=16)
        print(f"{repo}: downloaded in {time.time() - t:.0f}s", flush=True)
        rc = subprocess.run(f"HF_HUB_OFFLINE=1 python vlm_score.py --model {dst} --dtype fp16 --split train --ids-file {HOLD} "
                            f"--out ho_{tag}.csv > ho_{tag}.log 2>&1", shell=True).returncode
        lines = open(f"ho_{tag}.log", errors="replace").read().replace("\r", "\n").splitlines()
        keep = [l for l in lines if any(k in l for k in ["loading", "s/q", "ACCURACY", "warn", "Error", "fast path"])]
        print("\n".join(l[:250] for l in keep[-20:]))
        if rc:
            print("\n".join(l[:300] for l in lines[-40:]))
        print(f"--> {repo}: rc {rc}, {(time.time() - t) / 60:.1f} min", flush=True)
    except Exception as e:
        print(f"!!! {repo}: {repr(e)[:300]}")
    shutil.rmtree(dst, ignore_errors=True)

# %% 4. results (reference: Qwen3-VL-8B zero-shot 0.6107, Qwen3-VL-4B 0.5587; 8B-LoRA 0.7097)
import pandas as pd
for repo, tag in MODELS:
    if os.path.exists(f"ho_{tag}.csv"):
        d = pd.read_csv(f"ho_{tag}.csv").drop_duplicates("id")
        uni = (d[[f"lp_{L}" for L in "ABCDE"]].std(axis=1) < 1e-6).sum()
        print(f"{repo:28s} n={len(d)}  acc {(d.pred == d.answer).mean():.4f}  uniform-rows {uni}")
        !python stack.py --data "{DATA}" --train-csvs ho_{tag}.csv 2>&1 | grep -E "STACK"
