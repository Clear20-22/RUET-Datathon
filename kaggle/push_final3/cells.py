# %% 1. offline setup (Internet OFF): wheels from the private dataset ruet-wheels-g4 (transformers 5.26, bitsandbytes, peft)
# Final v3 = the complete inference pipeline in ONE Kaggle session (rules: inference must finish in a single 12 h
# session on 2x T4): LoRA-4B with Wikipedia context + Gemma-4-31B-it zero-shot (4-bit, fp16 matmuls) on the 3947
# test questions, then the stacker (logistic regression + text prior) fit on the fixed 596-question holdout scores
# made earlier with this same code (Gemma fp16 0.7970, LoRA-4B+KB 0.6930; stack 5x5 CV 0.8235).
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

# %%
%%writefile stack.py
{{file:stack.py}}

# %%
%%writefile kb.py
{{file:kb.py}}

# %% 3. inputs: test ids, Qwen3-VL-4B base + LoRA-4B adapter (epoch 2) + knowledge base, Gemma-4-31B-it, holdout scores
import json, shutil, threading
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
M4 = [os.path.dirname(f) for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True)
      if "Qwen3-VL-4B" in open(f).read()][0]
A4 = os.path.dirname(glob.glob("/kaggle/input/**/lora_q3vl4b/epoch2/adapter_config.json", recursive=True)[0])
KB = glob.glob("/kaggle/input/**/kb_leads.parquet", recursive=True)[0]
INP = os.path.dirname(KB)
HO = {k: f"{INP}/ho_{k}.csv" for k in ["g4", "l4kb"]}  # holdout scores from ruet-g4-31b-test / ruet-final2
SRC = os.path.dirname([f for f in glob.glob("/kaggle/input/**/config.json", recursive=True) if "31b" in f.lower()][0])
for k, v in dict(DATA=DATA, M4=M4, A4=A4, KB=KB, SRC=SRC, **HO).items():
    print(f"{k:5s} {v}")
assert all(os.path.exists(v) for v in HO.values()) and os.path.exists(f"{A4}/adapter_model.safetensors")
test_ids = [json.loads(l)["id"] for l in open(f"{DATA}/test.jsonl", encoding="utf-8")]
assert len(test_ids) == 3947
for g in range(2):
    open(f"test_ids_{g}.txt", "w").write("\n".join(test_ids[g::2]) + "\n")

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
copier = threading.Thread(target=copy_gemma)

# %% 4. LoRA-4B with Wikipedia context: one T4 each, the test split in two interleaved halves
copier.start()
base4 = f"python vlm_score.py --model {M4} --adapter {A4} --kb {KB}"
run([f"CUDA_VISIBLE_DEVICES={g} {base4} --split test --ids-file test_ids_{g}.txt --out te_l4kb_{g}.csv" for g in range(2)],
    ["l4kb_0.log", "l4kb_1.log"])
te = pd.concat([pd.read_csv(f"te_l4kb_{g}.csv") for g in range(2)]).drop_duplicates("id")
assert set(te.id) == set(test_ids), f"{len(set(test_ids) - set(te.id))} test ids missing"
te.to_csv("te_l4kb.csv", index=False)

# %% 5. Gemma-4-31B-it: one process, the 4-bit model split over both T4s; 4-bit matmuls in fp16 (T4 tensor cores),
# the rest in bf16; a question whose logits overflow in fp16 is redone with bf16 matmuls
copier.join()
!df -h /tmp | tail -1
from transformers import AutoProcessor
msg = [{"role": "system", "content": [{"type": "text", "text": "SYS"}]},
       {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q?"}]}]
tpl = AutoProcessor.from_pretrained(M).apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False)
assert tpl.endswith("<|turn>model\n<|channel>thought\n<channel|>"), "chat template differs from the screened one"
DEADLINE = NB_START + 11.5 * 3600
run([f"python vlm_score.py --model {M} --load-4bit --dtype bf16 --bnb-compute fp16 --deadline {DEADLINE} "
     f"--split test --out te_g4.csv"], ["g4.log"])
shutil.rmtree(M, ignore_errors=True)
te = pd.read_csv("te_g4.csv").drop_duplicates("id")
assert set(te.id) == set(test_ids), f"{len(set(test_ids) - set(te.id))} Gemma test ids missing"

# %% 6. stack on the holdout scores: Gemma + LoRA-4B+KB + text (main), without the text prior (robust), Gemma alone
TR, TE = f"{HO['g4']},{HO['l4kb']}", "te_g4.csv,te_l4kb.csv"
!python stack.py --data "{DATA}" --train-csvs {TR} --test-csvs {TE} --out submission.csv
!python stack.py --data "{DATA}" --train-csvs {TR} --test-csvs {TE} --no-text --out submission_robust.csv
!python stack.py --data "{DATA}" --train-csvs {HO['g4']} --test-csvs te_g4.csv --out submission_gemma.csv
sample = pd.read_csv(f"{DATA}/sample_submission.csv")
for f in ["submission.csv", "submission_robust.csv", "submission_gemma.csv"]:
    s = pd.read_csv(f)
    assert len(s) == 3947 and list(s.id) == list(sample.id) and s.answer.isin(list("ABCDE")).all(), f
    print(f"{f:22s} ok  letters {s.answer.value_counts(normalize=True).round(3).to_dict()}")
!head -3 submission.csv
print(f"NOTEBOOK TIME {(time.time() - NB_START) / 3600:.2f} h  (single session, Internet off, 2x T4)")
