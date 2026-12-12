# %% 1. offline setup (Internet OFF): wheels from the private dataset ruet-wheels-g4 (transformers 5.26, bitsandbytes)
# Gemma-4-31B-it zero-shot on the test set. Holdout 0.7903 alone in the bf16 screen (15 s/q on T4); stacked with
# LoRA-4B+KB 0.8275. PART A = holdout + test half 0, PART B = test half 1 (other account, in parallel).
PART = "B"
import glob, subprocess, sys, time, os
NB_START = time.time()
whl = glob.glob("/kaggle/input/**/*.whl", recursive=True)
print(len(whl), "wheels:", sorted(os.path.basename(w) for w in whl))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["USE_HUB_KERNELS"] = "0"
import torch, transformers, bitsandbytes
print("torch", torch.__version__, "transformers", transformers.__version__, "bnb", bitsandbytes.__version__,
      "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2, "needs GPU T4 x2"

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %% 3. inputs: the same fixed holdout as every other run (checked by checksum), the test halves, the model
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
test_ids = [json.loads(l)["id"] for l in open(f"{DATA}/test.jsonl", encoding="utf-8")]
assert len(test_ids) == 3947
for g in range(2):
    open(f"test_ids_{g}.txt", "w").write("\n".join(test_ids[g::2]) + "\n")
SRC = os.path.dirname([f for f in glob.glob("/kaggle/input/**/config.json", recursive=True) if "31b" in f.lower()][0])
print("model:", SRC, sorted(os.listdir(SRC)))

# /kaggle/input is slow for the random reads of loading (Qwen3.5-9B took 40 min to load from it): copy to local disk
t, M = time.time(), "/tmp/gemma-4-31b-it"
os.makedirs(M, exist_ok=True)
files = [f for f in os.listdir(SRC) if os.path.isfile(f"{SRC}/{f}")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: shutil.copyfile(f"{SRC}/{f}", f"{M}/{f}"), files))
print(f"copied {len(files)} files in {time.time() - t:.0f}s")
!df -h /tmp | tail -1
# the Kaggle Models copy is older than the HF repo used in the screen: the prompt must still end in the empty
# thought channel, so that the next token is the answer letter
from transformers import AutoProcessor
msg = [{"role": "system", "content": [{"type": "text", "text": "SYS"}]},
       {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q?"}]}]
tpl = AutoProcessor.from_pretrained(M).apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False)
print(repr(tpl[-200:]))
assert tpl.endswith("<|turn>model\n<|channel>thought\n<channel|>"), "chat template differs from the screened one"

# %% 4. score: one process, the 4-bit model split over both T4s. Matmuls in fp16 (T4 tensor cores), everything else
# bf16; a question whose logits overflow in fp16 is redone with bf16 matmuls. Rows are saved every 25 questions and
# the run stops cleanly before the 12 h session limit (a later run resumes from the CSV).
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
    print("\n".join(l for l in lines if any(k in l for k in ["ACCURACY", "warn", "4-bit layers", "loading"]))[-3000:])
    if p.returncode:
        print("\n".join(lines[-40:]))
    print(f"--> rc {p.returncode}, {(time.time() - t) / 60:.0f} min", flush=True)
    return p.returncode

DEADLINE = NB_START + 11.3 * 3600 if PART == "A" else NB_START + 5.5 * 3600  # PART B account has ~5.9 h of quota
base = f"python vlm_score.py --model {M} --load-4bit --dtype bf16 --bnb-compute fp16 --deadline {DEADLINE}"
if PART == "A":
    run(f"{base} --split train --ids-file {HOLD} --out ho_g4_31b_fast.csv", "ho_g4_31b_fast.log")
    run(f"{base} --split test --ids-file test_ids_0.txt --out te_g4_31b_0.csv", "te_g4_31b_0.log")
else:
    run(f"{base} --split test --ids-file test_ids_1.txt --out te_g4_31b_1.csv", "te_g4_31b_1.log")
shutil.rmtree(M, ignore_errors=True)

# %% 5. summary (reference: the bf16 screen got holdout 0.7903; LoRA-4B+KB 0.6930; Gemma + LoRA-4B+KB stack 0.8275)
for f in sorted(glob.glob("*_g4_31b*.csv")):
    d = pd.read_csv(f).drop_duplicates("id")
    uni = (d[[f"lp_{L}" for L in "ABCDE"]].std(axis=1) < 1e-6).sum()
    acc = f"  acc {(d.pred == d.answer).mean():.4f}" if "answer" in d else ""
    print(f"{f:24s} rows {len(d)}  uniform-rows {uni}{acc}")
if os.path.exists("ho_g4_31b_fast.csv"):
    !python stack.py --data "{DATA}" --train-csvs ho_g4_31b_fast.csv 2>&1 | grep -E "STACK"
print(f"notebook time {(time.time() - NB_START) / 3600:.2f} h")
