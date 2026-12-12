# %% 1. setup (internet on): same transformers stack as our LoRA training, so a model that scores here can also be fine-tuned.
# Zero-shot holdout screening, round 4: Gemma-4. In round 2 Gemma-4-12B gave non-finite logits on every row in fp16
# (activation overflow), so here it runs with bf16 compute; v1 also failed on fp32 pixel_values (now cast to the model dtype) (fp32 range; T4 emulates bf16, slower but no overflow).
# Many top-20 leaderboard teams reached 0.80+ in 2-5 submissions, so a stronger base model is the likely gap.
import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.26.0", "accelerate==1.16.0",
                "huggingface_hub==2.6.0", "peft==0.21.2", "bitsandbytes"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["USE_HUB_KERNELS"] = "0"
import torch, transformers, bitsandbytes
print("torch", torch.__version__, "transformers", transformers.__version__, "bnb", bitsandbytes.__version__, "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2
!df -h /tmp /kaggle/working | tail -2

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %% 3. the same fixed 20% holdout as all other runs (stratified by question type), checked by checksum
import glob, time, shutil, json, hashlib
import pandas as pd
from huggingface_hub import snapshot_download
from vlm_score import qtype
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
df = pd.DataFrame([json.loads(l) for l in open(f"{DATA}/train.jsonl", encoding="utf-8")])
df["qtype"] = df.question_bn.map(qtype)
hold = df.groupby("qtype", group_keys=False).sample(frac=0.2, random_state=42)
HOLD = "holdout_ids.txt"
open(HOLD, "w").write("\n".join(sorted(hold.id)) + "\n")
assert hashlib.md5(open(HOLD, "rb").read()).hexdigest() == "7a6155819f25c734625d5b647ba523a4", "holdout differs"
hids = sorted(hold.id)
for g in range(2):
    open(f"hold_{g}.txt", "w").write("\n".join(hids[g::2]) + "\n")

def show(log, rc, t, name):
    lines = open(log, errors="replace").read().replace("\r", "\n").splitlines()
    keep = [l for l in lines if any(k in l for k in ["loading", "s/q", "ACCURACY", "warn", "Error", "GB"])]
    print("\n".join(l[:250] for l in keep[-12:]))
    if rc:
        print("\n".join(l[:300] for l in lines[-40:]))
    print(f"--> {name}: rc {rc}, {(time.time() - t) / 60:.1f} min", flush=True)

def download(repo):
    t, dst = time.time(), f"/tmp/{repo.split('/')[1]}"
    snapshot_download(repo, local_dir=dst, max_workers=16)
    print(f"{repo}: downloaded in {time.time() - t:.0f}s", flush=True)
    return dst

# %% 4. Gemma-4-12B-it: original bf16 weights quantized to nf4 at load, one copy per T4, holdout split in two halves
t = time.time()
try:
    dst = download("google/gemma-4-12B-it")
    procs = [subprocess.Popen(f"CUDA_VISIBLE_DEVICES={g} HF_HUB_OFFLINE=1 python vlm_score.py --model {dst} --load-4bit "
                              f"--dtype bf16 --split train --ids-file hold_{g}.txt --out ho_g4_12b_{g}.csv > ho_g4_12b_{g}.log 2>&1",
                              shell=True) for g in range(2)]
    rcs = [p.wait() for p in procs]
    for g in range(2):
        show(f"ho_g4_12b_{g}.log", rcs[g], t, f"gemma-4-12B half {g}")
    if all(os.path.exists(f"ho_g4_12b_{g}.csv") for g in range(2)):
        pd.concat([pd.read_csv(f"ho_g4_12b_{g}.csv") for g in range(2)]).to_csv("ho_g4_12b.csv", index=False)
    shutil.rmtree(dst, ignore_errors=True)
except Exception as e:
    print(f"!!! gemma-4-12B: {repr(e)[:300]}")

# %% 5. Gemma-4-31B-it: original bf16 weights (63 GB) quantized to nf4 at load (vision + embeddings kept bf16),
# bf16 compute, split over both T4s. (v1 used the unsloth bnb-4bit repo: its vision layers fail under transformers 5.26.)
t = time.time()
try:
    dst = download("google/gemma-4-31B-it")
    from transformers import AutoProcessor  # print the prompt once: the answer letter must be the next token
    p = AutoProcessor.from_pretrained(dst)
    msg = [{"role": "system", "content": [{"type": "text", "text": "SYS"}]},
           {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q?"}]}]
    print(repr(p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)[-300:]))
    rc = subprocess.run(f"HF_HUB_OFFLINE=1 python vlm_score.py --model {dst} --load-4bit --dtype bf16 --split train --ids-file {HOLD} "
                        f"--out ho_g4_31b.csv > ho_g4_31b.log 2>&1", shell=True).returncode
    show("ho_g4_31b.log", rc, t, "gemma-4-31B")
    shutil.rmtree(dst, ignore_errors=True)
except Exception as e:
    print(f"!!! gemma-4-31B: {repr(e)[:300]}")

# %% 6. results (reference: LoRA-8B 0.7097, Qwen3.5-9B zero-shot 0.6980, Qwen3.8-27B 0.6946; our 3-model stack 0.7567)
for tag in ["g4_31b", "g4_12b"]:
    if os.path.exists(f"ho_{tag}.csv"):
        d = pd.read_csv(f"ho_{tag}.csv").drop_duplicates("id")
        uni = (d[[f"lp_{L}" for L in "ABCDE"]].std(axis=1) < 1e-6).sum()
        print(f"{tag:8s} n={len(d)}  acc {(d.pred == d.answer).mean():.4f}  uniform-rows {uni}")
        !python stack.py --data "{DATA}" --train-csvs ho_{tag}.csv 2>&1 | grep -E "STACK"
