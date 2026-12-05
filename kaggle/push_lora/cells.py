# %% 1. setup: exact library versions from ruet-weights-q3vl4b, plus peft
import glob, subprocess, sys, os
whl = glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "peft==0.21.2"], check=True)
os.makedirs("/kaggle/working/wheels", exist_ok=True)  # keep the peft wheel for the offline final notebook
subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", "/kaggle/working/wheels", "peft==0.21.2"], check=True)
# Kaggle ships torchao 0.10; peft >=0.21 raises ImportError if an old torchao is installed (we don't use it)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["HF_HUB_OFFLINE"] = "1"  # everything is local; never fetch from the Hub (same as the offline final run)
import torch, transformers, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "GPUs", torch.cuda.device_count())
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile train_lora.py
{{file:train_lora.py}}

# %% 3. fixed 20% holdout (stratified by question type), model path
import glob, os, json, pandas as pd
from vlm_score import qtype
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
MODEL = next(os.path.dirname(f) for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True)
             if "4B" in open(f).read())
df = pd.DataFrame([json.loads(l) for l in open(f"{DATA}/train.jsonl", encoding="utf-8")])
df["qtype"] = df.question_bn.map(qtype)
hold = df.groupby("qtype", group_keys=False).sample(frac=0.2, random_state=42)
open("holdout_ids.txt", "w").write("\n".join(sorted(hold.id)) + "\n")
print(DATA, MODEL, "holdout", len(hold), "train", len(df) - len(hold))

# %% warm-up: read the weight shards in parallel once (the /kaggle/input mount is slow on first random access)
import time, subprocess
t = time.time()
from concurrent.futures import ThreadPoolExecutor
def _read(f):
    with open(f, "rb") as fh:
        while fh.read(64 << 20):
            pass
with ThreadPoolExecutor(8) as ex:
    list(ex.map(_read, glob.glob(f"{MODEL}/*.safetensors")))
print(f"warm-up read {time.time() - t:.0f}s")

# %% 4. LoRA fine-tune Qwen3-VL-4B (2 epochs, eval on holdout after each)
!HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 python train_lora.py --model {MODEL} --holdout-ids holdout_ids.txt --out lora_q3vl4b --epochs 2

# %% 5. result
!cat lora_q3vl4b/BEST.txt
!du -sh lora_q3vl4b
