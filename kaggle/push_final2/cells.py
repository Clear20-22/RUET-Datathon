# %% 1. offline setup (Internet OFF): install wheels saved by ruet-weights-q3vl4b (transformers 5.26 also runs Qwen3.5)
# Final v2: LoRA-8B (ep2) + LoRA-4B with Wikipedia context + Qwen3.5-9B zero-shot + text prior, stacked on the
# 596-question holdout. Expected holdout accuracy (5x5 CV): 0.7567 (v1 stack 8B zero-shot + LoRA-4B: ~0.70).
import glob, subprocess, sys
whl = glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
print(len(whl), "wheels")
if whl:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)  # peft rejects torchao<0.16
import os; os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["USE_HUB_KERNELS"] = "0"  # hub kernels need internet
import torch, transformers, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2, "needs GPU T4 x2"
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %%
%%writefile kb.py
{{file:kb.py}}

# %% 3. locate inputs: base weights (8B, 4B, Qwen3.5-9B), the two LoRA adapters, the knowledge base, the holdout ids
import glob, os, time, json, subprocess
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
MODELS = {}
for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True):
    name = open(f).read().strip()
    tag = "q35_9b" if "Qwen3.5-9B" in name else "q3vl8b" if "8B" in name else "q3vl4b"
    MODELS[tag] = os.path.dirname(f)
M8, M4, M9 = MODELS["q3vl8b"], MODELS["q3vl4b"], MODELS["q35_9b"]
best4 = glob.glob("/kaggle/input/**/lora_q3vl4b/BEST.txt", recursive=True)[0]
A4 = os.path.join(os.path.dirname(best4), os.path.basename(open(best4).read().split("\t")[0]))  # .../epoch2
A8 = os.path.dirname(glob.glob("/kaggle/input/**/ruet-lora-q3vl8b-adapter/**/adapter_config.json", recursive=True)[0])
KB = glob.glob("/kaggle/input/**/kb_leads.parquet", recursive=True)[0]
HOLD = glob.glob("/kaggle/input/**/ruet-lora-q3vl4b/holdout_ids.txt", recursive=True)[0]
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
for k, v in dict(M8=M8, M4=M4, M9=M9, A8=A8, A4=A4, KB=KB, HOLD=HOLD, DATA=DATA).items():
    print(f"{k:4s} {v}")
assert os.path.exists(f"{A4}/adapter_config.json") and os.path.exists(f"{A8}/adapter_model.safetensors")
test_ids = [json.loads(l)["id"] for l in open(f"{DATA}/test.jsonl", encoding="utf-8")]
assert len(test_ids) == 3947

def warm(path):  # the /kaggle/input mount is slow on first random access: read the shards once, in parallel
    def r(f):
        with open(f, "rb") as fh:
            while fh.read(64 << 20):
                pass
    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(r, glob.glob(f"{path}/*.safetensors")))
    print(f"warm-up {os.path.basename(path)}: {time.time() - t:.0f}s", flush=True)

def run(cmds, logs):
    """Run shell commands in parallel (one per GPU), print progress every 2 min, fail loudly."""
    procs = [subprocess.Popen(c, shell=True, stdout=open(l, "w"), stderr=subprocess.STDOUT) for c, l in zip(cmds, logs)]
    def last(l):
        ls = [x for x in open(l, errors="replace").read().replace("\r", "\n").splitlines() if x.strip()]
        return ls[-1][:200] if ls else ""
    t = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(120)
        print(f"[{(time.time() - t) / 60:.0f} min]", " || ".join(last(l) for l in logs), flush=True)
    for p, l in zip(procs, logs):
        if p.returncode:
            print(open(l, errors="replace").read()[-3000:])
        assert p.returncode == 0, f"failed: see {l}"
    for l in logs:
        print("\n".join(x for x in open(l, errors="replace").read().splitlines() if "ACCURACY" in x or "warn" in x))
    print(f"done in {(time.time() - t) / 60:.0f} min", flush=True)

# Every model is scored on the holdout here too, with the same code as on test, so the stack weights are fit on
# scores made exactly like the test scores. Reference holdout accuracies: LoRA-4B+KB 0.6930, LoRA-8B 0.7097, Q3.5-9B 0.6980.

# %% 4. LoRA-4B with Wikipedia context: one T4 each, test split in two interleaved halves; GPU0 also does the holdout
warm(M4)
for g in range(2):
    open(f"test_ids_{g}.txt", "w").write("\n".join(test_ids[g::2]) + "\n")
base4 = f"python vlm_score.py --model {M4} --adapter {A4} --kb {KB}"
run([f"CUDA_VISIBLE_DEVICES=0 {base4} --split test --ids-file test_ids_0.txt --out te_l4kb_0.csv && "
     f"CUDA_VISIBLE_DEVICES=0 {base4} --split train --ids-file {HOLD} --out ho_l4kb.csv",
     f"CUDA_VISIBLE_DEVICES=1 {base4} --split test --ids-file test_ids_1.txt --out te_l4kb_1.csv"],
    ["l4kb_0.log", "l4kb_1.log"])
te = pd.concat([pd.read_csv(f"te_l4kb_{g}.csv") for g in range(2)]).drop_duplicates("id")
assert set(te.id) == set(test_ids), f"{len(set(test_ids) - set(te.id))} test ids missing"
te.to_csv("te_l4kb.csv", index=False)

# %% 5. LoRA-8B (epoch 2): fp16 8B is split over both T4s (adapter merged at load). Then a first full fallback.
warm(M8)
run([f"python vlm_score.py --model {M8} --adapter {A8} --split test --out te_l8b.csv && "
     f"python vlm_score.py --model {M8} --adapter {A8} --split train --ids-file {HOLD} --out ho_l8b.csv"], ["l8b.log"])
!python stack.py --data "{DATA}" --train-csvs ho_l8b.csv,ho_l4kb.csv --test-csvs te_l8b.csv,te_l4kb.csv --out submission_no9b.csv

# %% 6. Qwen3.5-9B zero-shot (fp16, split over both T4s; thinking off in the chat template)
warm(M9)
run([f"python vlm_score.py --model {M9} --dtype fp16 --split test --out te_q35_9b.csv && "
     f"python vlm_score.py --model {M9} --dtype fp16 --split train --ids-file {HOLD} --out ho_q35_9b.csv"], ["q35_9b.log"])

# %% 7. final stacks on the holdout: all three + text (best) and without the text prior (robust)
TR, TE = "ho_l8b.csv,ho_l4kb.csv,ho_q35_9b.csv", "te_l8b.csv,te_l4kb.csv,te_q35_9b.csv"
!python stack.py --data "{DATA}" --train-csvs {TR} --test-csvs {TE} --out submission.csv
!python stack.py --data "{DATA}" --train-csvs {TR} --test-csvs {TE} --no-text --out submission_robust.csv
for f in ["submission.csv", "submission_robust.csv", "submission_no9b.csv"]:
    assert os.path.exists(f) and sum(1 for _ in open(f)) == 3948, f"{f} must have 3947 rows + header"
for f in ["ho_l4kb.csv", "ho_l8b.csv", "ho_q35_9b.csv"]:
    d = pd.read_csv(f)
    print(f"{f:14s} holdout acc {(d.pred == d.answer).mean():.4f}")
!head -3 submission.csv && wc -l submission*.csv
