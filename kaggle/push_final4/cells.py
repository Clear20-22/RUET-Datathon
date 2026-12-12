# %% 1. offline setup (Internet OFF): wheels from the private dataset ruet-wheels-g4 (transformers 5.26, bitsandbytes, peft)
# Final v4 = the complete inference pipeline in ONE Kaggle session (rules: inference must finish in a single 12 h
# session on 2x T4). Same as final v3 (public LB 0.8191), but Gemma-4-31B-it now carries our QLoRA adapter
# (1 epoch on the 2380 non-holdout questions, trained over 3 sessions: ruet-g4-ft-1b, ruet-g4-ft-2, ruet-g4-ft-3).
# The fine-tuned Gemma is scored on the fixed 596-question holdout AND the 3947 test questions here, so the stack
# weights come from this run; LoRA-4B with Wikipedia context on test, its holdout scores from ruet-final2.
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

# %% 3. inputs: test ids, holdout ids (checksum), Qwen3-VL-4B + LoRA-4B (epoch 2) + knowledge base, Gemma + our adapter
import json, shutil, threading, hashlib
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
M4 = [os.path.dirname(f) for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True)
      if "Qwen3-VL-4B" in open(f).read()][0]
A4 = os.path.dirname(glob.glob("/kaggle/input/**/lora_q3vl4b/epoch2/adapter_config.json", recursive=True)[0])
KB = glob.glob("/kaggle/input/**/kb_leads.parquet", recursive=True)[0]
INP = os.path.dirname(KB)
HO = {"l4kb": f"{INP}/ho_l4kb.csv"}  # LoRA-4B+KB holdout scores from ruet-final2 (same code, same holdout)
AG = os.path.dirname(glob.glob("/kaggle/input/**/lora_g4/epoch1/adapter_config.json", recursive=True)[0])
SRC = os.path.dirname([f for f in glob.glob("/kaggle/input/**/config.json", recursive=True) if "31b" in f.lower()][0])
for k, v in dict(DATA=DATA, M4=M4, A4=A4, KB=KB, SRC=SRC, AG=AG, **HO).items():
    print(f"{k:5s} {v}")
assert all(os.path.exists(v) for v in HO.values()) and os.path.exists(f"{A4}/adapter_model.safetensors")
test_ids = [json.loads(l)["id"] for l in open(f"{DATA}/test.jsonl", encoding="utf-8")]
assert len(test_ids) == 3947
from vlm_score import qtype
df = pd.DataFrame([json.loads(l) for l in open(f"{DATA}/train.jsonl", encoding="utf-8")])
df["qtype"] = df.question_bn.map(qtype)
hold = df.groupby("qtype", group_keys=False).sample(frac=0.2, random_state=42)
HOLD = "holdout_ids.txt"
open(HOLD, "w").write("\n".join(sorted(hold.id)) + "\n")
assert hashlib.md5(open(HOLD, "rb").read()).hexdigest() == "7a6155819f25c734625d5b647ba523a4", "holdout differs"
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

# %% 5. fine-tuned Gemma-4-31B-it (LoRA kept unmerged on the 4-bit base): one process, the 4-bit model split over both T4s; 4-bit matmuls in fp16 (T4 tensor cores),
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
G = f"python vlm_score.py --model {M} --adapter {AG} --load-4bit --dtype bf16 --bnb-compute fp16 --deadline {DEADLINE}"
# holdout first (596 q, ~40 min): its ACCURACY line is the go/no-go for the fine-tune (zero-shot was 0.7970)
run([f"{G} --split train --ids-file {HOLD} --out ho_g4ft.csv"], ["g4ft_ho.log"])
!grep -a -i "accuracy" g4ft_ho.log | tail -3
run([f"{G} --split test --out te_g4ft.csv"], ["g4ft_te.log"])
shutil.rmtree(M, ignore_errors=True)
ho = pd.read_csv("ho_g4ft.csv").drop_duplicates("id")
assert set(ho.id) == set(hold.id), f"{len(set(hold.id) - set(ho.id))} Gemma holdout ids missing"
te = pd.read_csv("te_g4ft.csv").drop_duplicates("id")
assert set(te.id) == set(test_ids), f"{len(set(test_ids) - set(te.id))} Gemma test ids missing"

# %% 6. stack on the holdout scores: fine-tuned Gemma + LoRA-4B+KB + text (main), without the text prior (robust),
# fine-tuned Gemma + text, and fine-tuned Gemma alone (plain argmax = the onsite candidate). Pick on the CV lines.
TR, TE = f"ho_g4ft.csv,{HO['l4kb']}", "te_g4ft.csv,te_l4kb.csv"
!python stack.py --data "{DATA}" --train-csvs {TR} --test-csvs {TE} --out submission.csv
!python stack.py --data "{DATA}" --train-csvs {TR} --test-csvs {TE} --no-text --out submission_robust.csv
!python stack.py --data "{DATA}" --train-csvs ho_g4ft.csv --test-csvs te_g4ft.csv --out submission_gemma_ft_text.csv
te.set_index("id").loc[test_ids, "pred"].rename("answer").reset_index().to_csv("submission_gemma_ft.csv", index=False)
print("fine-tuned Gemma holdout argmax acc", round((ho.set_index("id").pred == df.set_index("id").loc[ho.id].answer).mean(), 4))
sample = pd.read_csv(f"{DATA}/sample_submission.csv")
for f in ["submission.csv", "submission_robust.csv", "submission_gemma_ft_text.csv", "submission_gemma_ft.csv"]:
    s = pd.read_csv(f)
    assert len(s) == 3947 and list(s.id) == list(sample.id) and s.answer.isin(list("ABCDE")).all(), f
    print(f"{f:22s} ok  letters {s.answer.value_counts(normalize=True).round(3).to_dict()}")
!head -3 submission.csv
print(f"NOTEBOOK TIME {(time.time() - NB_START) / 3600:.2f} h  (single session, Internet off, 2x T4)")
