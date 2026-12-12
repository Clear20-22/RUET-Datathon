# %% 1. setup: same library versions as training (wheels from ruet-weights-q3vl4b + peft from ruet-lora-q3vl4b)
# RAG ablation on the 596-question holdout (never used in training):
#   {base 4B, LoRA 4B, 8B} x {no context, Wikipedia context}. Both GPUs are used throughout.
import glob, subprocess, sys, os
whl = glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
print(len(whl), "wheels:", sorted(os.path.basename(w) for w in whl))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)  # peft rejects torchao<0.16
os.environ["USE_HUB_KERNELS"] = "0"  # hub kernels need internet at load time (they crashed LoRA v3 offline)
import torch, transformers, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "GPUs", torch.cuda.device_count())
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile kb.py
{{file:kb.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %% 3. inputs: data, holdout ids, LoRA adapter, knowledge base; weights from the Hub (fast) or the mount (fallback)
import glob, os, time, json, filecmp
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
HOLD = glob.glob("/kaggle/input/**/ruet-lora-q3vl4b/holdout_ids.txt", recursive=True)[0]
best_txt = glob.glob("/kaggle/input/**/lora_q3vl4b/BEST.txt", recursive=True)[0]
ADAPTER = os.path.join(os.path.dirname(best_txt), os.path.basename(open(best_txt).read().split("\t")[0]))
KB = glob.glob("/kaggle/input/**/kb_leads.parquet", recursive=True)[0]
assert os.path.exists(f"{ADAPTER}/adapter_config.json")
print("data", DATA, "\nholdout", HOLD, "\nadapter", ADAPTER, open(best_txt).read().strip(), "\nkb", KB)

def mount_of(tag):
    return next(os.path.dirname(f) for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True)
                if tag in open(f).read())

def fetch(repo, tag):
    """Hub download to local disk (~250 MB/s here) instead of the slow /kaggle/input mount; same files as the mount."""
    mount, dst, t = mount_of(tag), f"/tmp/{repo.split('/')[1]}", time.time()
    try:
        snapshot_download(repo, local_dir=dst, max_workers=16)
        same = all(filecmp.cmp(f"{dst}/{f}", f"{mount}/{f}", shallow=False)
                   for f in ["config.json", "model.safetensors.index.json", "tokenizer_config.json"])
        sizes = all(os.path.getsize(f) == os.path.getsize(f"{mount}/{os.path.basename(f)}") for f in glob.glob(f"{dst}/*.safetensors"))
        assert same and sizes, "hub copy differs from the mounted weights"
        print(f"{repo}: hub download {time.time() - t:.0f}s, identical to the mount")
        return dst
    except Exception as e:
        print(f"{repo}: hub download failed ({repr(e)[:150]}), using the mount")
        return mount

M4 = fetch("Qwen/Qwen3-VL-4B-Instruct", "4B")

# knowledge-base sanity check on the holdout: coverage + two example contexts
from kb import KB as _KB
kb = _KB(KB)
ho = [r for r in map(json.loads, open(f"{DATA}/train.jsonl", encoding="utf-8")) if r["id"] in set(open(HOLD).read().split())]
ctx = [kb.contexts(r["question_bn"], r["options_bn"]) for r in ho]
hits = [sum(bool(c) for c in cs) for cs in ctx]
print(f"holdout {len(ho)}: options with a snippet {sum(hits) / (5 * len(ho)):.3f}, questions with >=2 snippets {sum(h >= 2 for h in hits) / len(ho):.3f}")
for r, cs in [(r, cs) for r, cs in zip(ho, ctx) if sum(map(bool, cs)) >= 3][:2]:
    print("\nQ:", r["question_bn"], "| answer", r["answer"])
    for L, o, c in zip("ABCDE", r["options_bn"], cs):
        print(f"  {L}. {o}: {c[:160]}")
open("holdout_kb_hits.json", "w").write(json.dumps(dict(zip([r["id"] for r in ho], hits))))
del kb

def run_parallel(chains, poll=120):
    """chains[g] = list of vlm_score.py argument strings, run one after another on GPU g; both GPUs at once."""
    procs = []
    for g, cmds in enumerate(chains):
        sh = " && ".join(f"CUDA_VISIBLE_DEVICES={g} python vlm_score.py {c}" for c in cmds)
        procs.append(subprocess.Popen(sh, shell=True, stdout=open(f"gpu{g}.log", "w"), stderr=subprocess.STDOUT))
    def last(g):
        lines = [l for l in open(f"gpu{g}.log", errors="replace").read().replace("\r", "\n").splitlines() if l.strip()]
        return lines[-1][:200] if lines else ""
    t = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(poll)
        print(f"[{(time.time() - t) / 60:.0f} min]", " || ".join(f"gpu{g}: {last(g)}" for g in range(len(procs))), flush=True)
    for g, p in enumerate(procs):
        log = open(f"gpu{g}.log", errors="replace").read()
        print(f"\n===== GPU {g} =====\n" + "\n".join(l for l in log.splitlines() if "ACCURACY" in l or "loading" in l or "merged" in l or "knowledge" in l))
        if p.returncode:
            print(log[-3000:])
        assert p.returncode == 0, f"GPU {g} failed (see gpu{g}.log)"

# %% 4. phase 1, 4B (one model per GPU): GPU0 = base 4B, GPU1 = LoRA 4B; each without and with Wikipedia context
H = f"--split train --ids-file {HOLD}"
run_parallel([
    [f"--model {M4} {H} --out ho_q3vl4b.csv", f"--model {M4} {H} --kb {KB} --out ho_q3vl4b_kb.csv"],
    [f"--model {M4} --adapter {ADAPTER} {H} --out ho_q3vl4b_lora.csv",
     f"--model {M4} --adapter {ADAPTER} {H} --kb {KB} --out ho_q3vl4b_lora_kb.csv"],
])

# %% 5. phase 2, 8B (fp16 ~17 GB: spans both GPUs): without and with context. ho_q3vl8b*.csv also feed the final stacker.
import shutil; shutil.rmtree("/tmp/Qwen3-VL-4B-Instruct", ignore_errors=True)  # free disk for the 8B download
M8 = fetch("Qwen/Qwen3-VL-8B-Instruct", "8B")
!python vlm_score.py --model {M8} {H} --out ho_q3vl8b.csv
!python vlm_score.py --model {M8} {H} --kb {KB} --out ho_q3vl8b_kb.csv

# %% 6. results: accuracy per run, the effect of context where the KB found something, and stacks (5x5 CV on the holdout)
import pandas as pd, numpy as np
runs = ["ho_q3vl4b", "ho_q3vl4b_kb", "ho_q3vl4b_lora", "ho_q3vl4b_lora_kb", "ho_q3vl8b", "ho_q3vl8b_kb"]
R = {k: pd.read_csv(f"{k}.csv").drop_duplicates("id").set_index("id") for k in runs if os.path.exists(f"{k}.csv")}
hits = pd.Series(json.load(open("holdout_kb_hits.json")))
grp = pd.cut(hits, [-1, 0, 1, 5], labels=["0 snippets", "1 snippet", ">=2 snippets"])
tab = pd.DataFrame({k: (d.pred == d.answer) for k, d in R.items()})
print("== holdout accuracy ==\n", tab.mean().round(4).to_string())
print("\n== by KB coverage (n) ==\n", tab.groupby(grp.reindex(tab.index)).mean().round(3).assign(n=grp.value_counts()).to_string())
print("\n== by question type ==\n", tab.groupby(R[runs[0]].qtype).mean().round(3).assign(n=R[runs[0]].qtype.value_counts()).to_string())
for combo in [["ho_q3vl8b", "ho_q3vl4b_lora"], ["ho_q3vl8b_kb", "ho_q3vl4b_lora_kb"],
              ["ho_q3vl8b", "ho_q3vl8b_kb", "ho_q3vl4b_lora", "ho_q3vl4b_lora_kb"]]:
    if all(k in R for k in combo):
        csvs = ",".join(f"{k}.csv" for k in combo)
        print(f"\n### stack: {' + '.join(combo)} + text", flush=True)
        !python stack.py --data "{DATA}" --train-csvs {csvs} 2>&1 | grep -E "alone|STACK|weights"
