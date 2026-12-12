# %% 1. offline setup (Internet OFF): wheels from the private dataset ruet-wheels-g4 (transformers 5.26, bitsandbytes, peft)
# Gemma-4-31B-it QLoRA fine-tune, epoch 1 on the 2380 non-holdout train questions, split over several sessions:
# this session trains until DEADLINE_H after the notebook start, then saves lora_g4/partial (adapter + optimizer +
# position in the epoch); the next session resumes from it (checked locally: stop + resume == one straight run).
# Speed test: 11.06 s/example, 4-bit matmuls fp16, rest bf16, memory 11.0 / 10.8 GB.
CHUNK, DEADLINE_H, RESUME = 1, 3.0, None
import glob, subprocess, sys, time, os
NB_START = time.time()
whl = glob.glob("/kaggle/input/**/*.whl", recursive=True)
print(len(whl), "wheels:", sorted(os.path.basename(w) for w in whl))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["USE_HUB_KERNELS"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch, transformers, bitsandbytes, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "bnb", bitsandbytes.__version__,
      "peft", peft.__version__, "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2, "needs GPU T4 x2"

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile train_lora.py
{{file:train_lora.py}}

# %% 3. the fixed holdout (checked by checksum; never trained on) and the model, copied to local disk
import json, hashlib, shutil
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from vlm_score import qtype
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
df = pd.DataFrame([json.loads(l) for l in open(f"{DATA}/train.jsonl", encoding="utf-8")])
df["qtype"] = df.question_bn.map(qtype)
hold = df.groupby("qtype", group_keys=False).sample(frac=0.2, random_state=42)
HOLD = "holdout_ids.txt"
open(HOLD, "w").write("\n".join(sorted(hold.id)) + "\n")
assert hashlib.md5(open(HOLD, "rb").read()).hexdigest() == "7a6155819f25c734625d5b647ba523a4", "holdout differs"
if RESUME is None and CHUNK > 1:
    RESUME = os.path.dirname(glob.glob("/kaggle/input/**/partial/trainer_state.pt", recursive=True)[0])
print("resume from:", RESUME)
SRC = os.path.dirname([f for f in glob.glob("/kaggle/input/**/config.json", recursive=True) if "31b" in f.lower()][0])
t, M = time.time(), "/tmp/gemma-4-31b-it"
os.makedirs(M, exist_ok=True)
files = [f for f in os.listdir(SRC) if os.path.isfile(f"{SRC}/{f}")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: shutil.copyfile(f"{SRC}/{f}", f"{M}/{f}"), files))
print(f"copied {len(files)} files in {time.time() - t:.0f}s")

# %% 4. train until the deadline (progress every 50 examples, a crash-safety checkpoint every 200)
def run(cmd, log):
    p = subprocess.Popen(cmd, shell=True, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    def last():
        ls = [x for x in open(log, errors="replace").read().replace("\r", "\n").splitlines() if x.strip()]
        return ls[-1][:250] if ls else ""
    t = time.time()
    while p.poll() is None:
        time.sleep(120)
        print(f"[{(time.time() - t) / 60:.0f} min] {last()}", flush=True)
    lines = open(log, errors="replace").read().splitlines()
    print("\n".join(l for l in lines if any(k in l for k in ["trainable", "resumed", "loaded", "ep1 ", "skip", "saved",
                                                             "STOPPED", "BEST", "rror"]))[-5000:])
    if p.returncode:
        print("\n".join(lines[-40:]))
    print(f"--> rc {p.returncode}, {(time.time() - t) / 60:.0f} min", flush=True)
    return p.returncode

cmd = (f"python train_lora.py --model {M} --load-4bit --dtype bf16 --bnb-compute fp16 --device-map auto "
       f"--max-memory 0:10GiB,1:15GiB --holdout-ids {HOLD} --epochs 1 --accum 8 --lr 1e-4 --rank 16 --no-eval "
       f"--log-every 50 --save-every 200 --deadline {NB_START + DEADLINE_H * 3600} --out lora_g4"
       + (f" --resume {RESUME}" if RESUME else ""))
print(cmd)
rc = run(cmd, f"train_chunk{CHUNK}.log")
shutil.rmtree(M, ignore_errors=True)
!ls -la lora_g4 lora_g4/* 2>/dev/null; du -sh lora_g4
!cat lora_g4/STOPPED.txt lora_g4/BEST.txt 2>/dev/null
print(f"notebook time {(time.time() - NB_START) / 3600:.2f} h")
assert rc == 0
