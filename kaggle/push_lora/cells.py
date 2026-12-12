# %% 1. setup: exact library versions from ruet-weights-q3vl4b, plus peft
import glob, subprocess, sys, os
whl = glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "peft==0.21.2"], check=True)
os.makedirs("/kaggle/working/wheels", exist_ok=True)  # keep the peft wheel for the offline final notebook
subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", "/kaggle/working/wheels", "peft==0.21.2"], check=True)
# Kaggle ships torchao 0.10; peft >=0.21 raises ImportError if an old torchao is installed (we don't use it)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["USE_HUB_KERNELS"] = "0"  # transformers 5.x fetches "hub kernels" by default; offline that raises (v3 crash)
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
MOUNT = next(os.path.dirname(f) for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True)
             if "4B" in open(f).read())
df = pd.DataFrame([json.loads(l) for l in open(f"{DATA}/train.jsonl", encoding="utf-8")])
df["qtype"] = df.question_bn.map(qtype)
hold = df.groupby("qtype", group_keys=False).sample(frac=0.2, random_state=42)
open("holdout_ids.txt", "w").write("\n".join(sorted(hold.id)) + "\n")
print(DATA, MOUNT, "holdout", len(hold), "train", len(df) - len(hold))

# %% model: the /kaggle/input mount took 27 min to load 4B in v3, so (internet is on here) fetch the same
# weights from the Hub to local disk (~1-2 min). The offline final notebook keeps using the mount + warm-up.
import time, shutil, filecmp
from huggingface_hub import snapshot_download
t = time.time()
try:
    MODEL = "/tmp/Qwen3-VL-4B-Instruct"
    snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_dir=MODEL, max_workers=16)
    same = all(filecmp.cmp(f"{MODEL}/{f}", f"{MOUNT}/{f}", shallow=False)
               for f in ["config.json", "model.safetensors.index.json", "tokenizer_config.json"])
    sizes = all(os.path.getsize(f) == os.path.getsize(f"{MOUNT}/{os.path.basename(f)}") for f in glob.glob(f"{MODEL}/*.safetensors"))
    print(f"hub download {time.time() - t:.0f}s, identical to the mounted copy: config {same}, shard sizes {sizes}")
    assert same and sizes
except Exception as e:
    print("hub download failed, using the mount:", repr(e)[:200])
    MODEL = MOUNT
# measure (in the background, while training) how fast a parallel read of the mount is: the final notebook needs it
open("warm.py", "w").write(f"""import glob, time
from concurrent.futures import ThreadPoolExecutor
def r(f):
    with open(f, "rb") as fh:
        while fh.read(64 << 20): pass
t = time.time()
with ThreadPoolExecutor(8) as ex: list(ex.map(r, glob.glob("{MOUNT}/*.safetensors")))
print(f"parallel read of the mounted 4B shards: {{time.time() - t:.0f}}s", flush=True)
""")
import subprocess; subprocess.Popen(f"python warm.py > warm.log 2>&1", shell=True)
print("MODEL =", MODEL)

# %% 4. LoRA fine-tune Qwen3-VL-4B (2 epochs, eval on holdout after each)
!HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 CUDA_VISIBLE_DEVICES=0 python train_lora.py --model {MODEL} --holdout-ids holdout_ids.txt --out lora_q3vl4b --epochs 2

# %% 5. result
!cat warm.log
assert os.path.exists("lora_q3vl4b/BEST.txt"), "training failed: see the log above"  # makes the run status ERROR
!cat lora_q3vl4b/BEST.txt
!du -sh lora_q3vl4b
