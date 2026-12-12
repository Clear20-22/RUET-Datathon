# %% 1. offline setup (Internet OFF): install wheels saved by ruet-weights-q3vl4b
import glob, subprocess, sys
whl = glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
print(len(whl), "wheels")
if whl:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)  # peft rejects torchao<0.16
import os; os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["USE_HUB_KERNELS"] = "0"  # hub kernels need internet (crashed LoRA v3)
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "GPUs", torch.cuda.device_count())
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %% 3. locate inputs: weights (8B, 4B), the LoRA adapter, its holdout ids and holdout scores
import glob, os, time
from concurrent.futures import ThreadPoolExecutor
MODELS = {}
for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True):
    name = open(f).read().strip()
    MODELS["q3vl8b" if "8B" in name else "q3vl4b"] = os.path.dirname(f)
M8, M4 = MODELS["q3vl8b"], MODELS["q3vl4b"]
best_txt = glob.glob("/kaggle/input/**/lora_q3vl4b/BEST.txt", recursive=True)[0]
LORA_DIR = os.path.dirname(best_txt)
best_ep = os.path.basename(open(best_txt).read().split("\t")[0])  # e.g. "epoch2"
ADAPTER = os.path.join(LORA_DIR, best_ep)
HO_LORA = os.path.join(LORA_DIR, f"holdout_{best_ep}.csv")  # LoRA-4B scores on the 596 holdout questions
HOLD = glob.glob("/kaggle/input/**/ruet-lora-q3vl4b/holdout_ids.txt", recursive=True)[0]
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
print("8B", M8, "\n4B", M4, "\nadapter", ADAPTER, open(best_txt).read().strip(), "\nholdout", HOLD, HO_LORA)
assert os.path.exists(f"{ADAPTER}/adapter_config.json") and os.path.exists(HO_LORA)

def warm(path):  # the /kaggle/input mount is slow on first random access: read the shards once, in parallel
    def r(f):
        with open(f, "rb") as fh:
            while fh.read(64 << 20):
                pass
    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(r, glob.glob(f"{path}/*.safetensors")))
    print(f"warm-up {os.path.basename(path)}: {time.time() - t:.0f}s")

# The stacker is fit on the holdout only: the LoRA model saw the other 2380 train questions,
# so its scores there are over-confident. 8B is zero-shot, so its holdout scores are clean too.

# %% 4. Qwen3-VL-8B (zero-shot) on test + holdout; write fallback submissions as soon as it is done
warm(M8)
!python vlm_score.py --model {M8} --split test --out te_q3vl8b.csv --submission submission_8b_only.csv
!python vlm_score.py --model {M8} --split train --ids-file {HOLD} --out ho_q3vl8b.csv
!python stack.py --data "{DATA}" --train-csvs ho_q3vl8b.csv --test-csvs te_q3vl8b.csv --out submission_8b_text.csv
assert os.path.exists("te_q3vl8b.csv") and os.path.exists("ho_q3vl8b.csv"), "8B scoring failed"

# %% 5. LoRA-4B on test: 4B fits on one T4, so score the two halves of test in parallel, one per GPU
import json, subprocess, pandas as pd
warm(M4)
test_ids = [json.loads(l)["id"] for l in open(f"{DATA}/test.jsonl", encoding="utf-8")]
procs = []
for g in range(2):
    open(f"test_ids_{g}.txt", "w").write("\n".join(test_ids[g::2]) + "\n")  # interleaved: both halves mix all types
    cmd = (f"CUDA_VISIBLE_DEVICES={g} python vlm_score.py --model {M4} --adapter {ADAPTER} --split test "
           f"--ids-file test_ids_{g}.txt --out te_q3vl4b_lora_{g}.csv")
    procs.append(subprocess.Popen(cmd, shell=True, stdout=open(f"te_lora_{g}.log", "w"), stderr=subprocess.STDOUT))
def last_line(g):
    lines = [l for l in open(f"te_lora_{g}.log", errors="replace").read().replace("\r", "\n").splitlines() if l.strip()]
    return lines[-1][:220] if lines else ""
t = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(120)
    print(f"[{(time.time() - t) / 60:.0f} min]", " || ".join(f"gpu{g}: {last_line(g)}" for g in range(2)), flush=True)
for g, p in enumerate(procs):
    if p.returncode:
        print(open(f"te_lora_{g}.log", errors="replace").read()[-3000:])
    assert p.returncode == 0, f"LoRA-4B scoring on GPU {g} failed (see te_lora_{g}.log)"
te = pd.concat([pd.read_csv(f"te_q3vl4b_lora_{g}.csv") for g in range(2)]).drop_duplicates("id")
assert set(te.id) == set(test_ids), f"{len(set(test_ids) - set(te.id))} test ids missing"
te.to_csv("te_q3vl4b_lora.csv", index=False)
print(f"LoRA-4B test done in {(time.time() - t) / 60:.0f} min, {len(te)} rows")

# %% 6. final stacks on the holdout: 8B + LoRA-4B + text (best) and without text (robust)
!python stack.py --data "{DATA}" --train-csvs ho_q3vl8b.csv,{HO_LORA} --test-csvs te_q3vl8b.csv,te_q3vl4b_lora.csv --out submission.csv
!python stack.py --data "{DATA}" --train-csvs ho_q3vl8b.csv,{HO_LORA} --test-csvs te_q3vl8b.csv,te_q3vl4b_lora.csv --no-text --out submission_robust.csv
for f in ["submission.csv", "submission_robust.csv"]:  # cell 4 writes other names, so these exist only if this cell worked
    assert os.path.exists(f) and sum(1 for _ in open(f)) == 3948, f"{f} must have 3947 rows + header"
!head -3 submission.csv && wc -l submission*.csv
