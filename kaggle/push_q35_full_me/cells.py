# %% 1. setup (internet on): the same library versions as our offline wheels, so the adapter loads in the final notebook
import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.26.0", "accelerate==1.16.0",
                "huggingface_hub==2.6.0", "peft==0.21.2"], check=True)
# Kaggle ships torchao 0.10; peft >=0.21 raises ImportError if an old torchao is installed (we don't use it)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["USE_HUB_KERNELS"] = "0"  # transformers 5.x fetches "hub kernels" by default; offline that raises
import torch, transformers, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2, "needs GPU T4 x2: Qwen3.5-9B in fp16 is split over both"
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile train_lora.py
{{file:train_lora.py}}

# %% 3. data: ALL 2976 train questions (no holdout, no evaluation; BEST = last epoch).
import glob, os
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
print(DATA)
# second session: the epoch-1 state of the first session is attached as input -> resume with epoch 2
prev = glob.glob("/kaggle/input/**/lora_q35_9b_full/epoch1/trainer_state.pt", recursive=True)
RESUME = os.path.dirname(prev[0]) if prev else ""
print("resume from:", RESUME or "(none: epoch 1 in this session)")

# %% 4. model weights from the Hub to local disk (Apache-2.0)
import time
from huggingface_hub import snapshot_download
t = time.time()
MODEL = "/tmp/Qwen3.5-9B"
snapshot_download("Qwen/Qwen3.5-9B", local_dir=MODEL, max_workers=16)
print(f"downloaded in {time.time() - t:.0f}s")

# %% 5. LoRA fine-tune Qwen3.5-9B (zero-shot holdout 0.6980) on all data, split over both T4s. Train images capped
# at 512*28*28 (9B is ~1 GB bigger than 8B, which peaked at 14.0/15 GB with 768*28*28). 2 epochs may not fit in one
# 12 h session, so the first session runs epoch 1 and saves the full state; the second resumes with epoch 2.
ARGS = f"--resume {RESUME}" if RESUME else "--stop-after 1"
!HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 python train_lora.py --model {MODEL} --out lora_q35_9b_full --epochs 2 --device-map auto --train-max-pixels 401408 {ARGS}

# %% 6. result
assert os.path.exists("lora_q35_9b_full/BEST.txt"), "training failed: see the log above"  # makes the run status ERROR
!cat lora_q35_9b_full/BEST.txt
!du -sh lora_q35_9b_full/*
