# %% 1. offline setup (Internet OFF): wheels from the private dataset ruet-wheels-g4 (transformers 5.26, bitsandbytes, peft)
# Holdout scores of the fine-tuned Gemma-4-31B-it (adapter from ruet-g4-ft-3c) on the fixed 596-question holdout,
# for fitting the stack weights. Same command as ruet-final4.
import glob, subprocess, sys, time, os
NB_START = time.time()
whl = glob.glob("/kaggle/input/**/*.whl", recursive=True)
print(len(whl), "wheels:", sorted(os.path.basename(w) for w in whl))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)  # peft rejects torchao<0.16
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["USE_HUB_KERNELS"] = "0"
import torch, transformers, bitsandbytes, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "bnb", bitsandbytes.__version__,
      "peft", peft.__version__, "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2, "needs GPU T4 x2"
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}


# %% 3. inputs: test ids, Gemma + our adapter
import json, shutil, hashlib
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
DATA = os.path.dirname(glob.glob("/kaggle/input/**/test.jsonl", recursive=True)[0])
AG = os.path.dirname(glob.glob("/kaggle/input/**/lora_g4/epoch1/adapter_config.json", recursive=True)[0])
SRC = os.path.dirname([f for f in glob.glob("/kaggle/input/**/config.json", recursive=True) if "31b" in f.lower()][0])
for k, v in dict(DATA=DATA, SRC=SRC, AG=AG).items():
    print(f"{k:5s} {v}")
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
from vlm_score import qtype
df = pd.DataFrame([json.loads(l) for l in open(f"{DATA}/train.jsonl", encoding="utf-8")])
df["qtype"] = df.question_bn.map(qtype)
hold = df.groupby("qtype", group_keys=False).sample(frac=0.2, random_state=42)
HOLD = "holdout_ids.txt"
open(HOLD, "w").write("\n".join(sorted(hold.id)) + "\n")
assert hashlib.md5(open(HOLD, "rb").read()).hexdigest() == "7a6155819f25c734625d5b647ba523a4", "holdout differs"

def run(cmds, logs):
    """Run shell commands in parallel, print progress every 2 min, fail loudly."""
    procs = [subprocess.Popen(c, shell=True, stdout=open(l, "w"), stderr=subprocess.STDOUT) for c, l in zip(cmds, logs)]
    def last(l):
        ls = [x for x in open(l, errors="replace").read().replace("\r", "\n").splitlines() if x.strip()]
        return ls[-1][:220] if ls else ""
    t = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(120)
        print(f"[{(time.time() - t) / 60:.0f} min]", " || ".join(last(l) for l in logs), flush=True)
    for p, l in zip(procs, logs):
        if p.returncode:
            print(open(l, errors="replace").read()[-3000:])
        assert p.returncode == 0, f"failed: see {l}"
    for l in logs:
        print("\n".join(x for x in open(l, errors="replace").read().splitlines() if "warn" in x.lower())[-1500:])
    print(f"done in {(time.time() - t) / 60:.0f} min (notebook {(time.time() - NB_START) / 3600:.2f} h)", flush=True)

# /kaggle/input is slow for the random reads of loading: copy Gemma (62.5 GB) to local disk in the background
# while LoRA-4B runs
M = "/tmp/gemma-4-31b-it"
def copy_gemma():
    t = time.time()
    os.makedirs(M, exist_ok=True)
    files = [f for f in os.listdir(SRC) if os.path.isfile(f"{SRC}/{f}")]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda f: shutil.copyfile(f"{SRC}/{f}", f"{M}/{f}"), files))
    print(f"[background] copied {len(files)} Gemma files in {time.time() - t:.0f}s", flush=True)
t0 = time.time(); copy_gemma()

# %% 4. fine-tuned Gemma-4-31B-it (LoRA kept unmerged on the 4-bit base): one process, the 4-bit model split over both T4s; 4-bit matmuls in fp16 (T4 tensor cores),
# the rest in bf16; a question whose logits overflow in fp16 is redone with bf16 matmuls
!df -h /tmp | tail -1
from transformers import AutoProcessor
msg = [{"role": "system", "content": [{"type": "text", "text": "SYS"}]},
       {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q?"}]}]
tpl = AutoProcessor.from_pretrained(M).apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False)
assert tpl.endswith("<|turn>model\n<|channel>thought\n<channel|>"), "chat template differs from the screened one"
DEADLINE = NB_START + 11.5 * 3600
G = f"python vlm_score.py --model {M} --adapter {AG} --load-4bit --dtype bf16 --bnb-compute fp16 --deadline {DEADLINE}"
run([f"{G} --split train --ids-file {HOLD} --out ho_g4ft.csv"], ["g4ft_ho.log"])
!grep -a -i "accuracy" g4ft_ho.log | tail -3
shutil.rmtree(M, ignore_errors=True)
ho = pd.read_csv("ho_g4ft.csv").drop_duplicates("id")
assert set(ho.id) == set(hold.id), f"{len(set(hold.id) - set(ho.id))} holdout ids missing"
print(f"NOTEBOOK TIME {(time.time() - NB_START) / 3600:.2f} h")
