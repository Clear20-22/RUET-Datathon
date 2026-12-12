# %% 1. offline setup (Internet OFF): wheels from the private dataset ruet-wheels-g4 (transformers 5.26, bitsandbytes, peft)
# Final v4 (Gemma only): the fine-tuned Gemma-4-31B-it (QLoRA, 1 epoch on the 2380 non-holdout questions, trained over
# 3 sessions: ruet-g4-ft-1b, ruet-g4-ft-2, ruet-g4-ft-3c) answers the 3947 test questions in ONE Kaggle session
# (2x T4, Internet off). Plain argmax of the answer-letter log-probs.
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
test_ids = [json.loads(l)["id"] for l in open(f"{DATA}/test.jsonl", encoding="utf-8")]
assert len(test_ids) == 3947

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
run([f"{G} --split test --out te_g4ft.csv"], ["g4ft_te.log"])
shutil.rmtree(M, ignore_errors=True)
te = pd.read_csv("te_g4ft.csv").drop_duplicates("id")
assert set(te.id) == set(test_ids), f"{len(set(test_ids) - set(te.id))} Gemma test ids missing"

# %% 5. submission: fine-tuned Gemma alone (argmax)
te.set_index("id").loc[test_ids, "pred"].rename("answer").reset_index().to_csv("submission.csv", index=False)
sample = pd.read_csv(f"{DATA}/sample_submission.csv")
s = pd.read_csv("submission.csv")
assert len(s) == 3947 and list(s.id) == list(sample.id) and s.answer.isin(list("ABCDE")).all()
print("submission.csv ok  letters", s.answer.value_counts(normalize=True).round(3).to_dict())
!head -3 submission.csv
print(f"NOTEBOOK TIME {(time.time() - NB_START) / 3600:.2f} h  (single session, Internet off, 2x T4)")
