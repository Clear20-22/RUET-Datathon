# %% 1. offline setup (Internet OFF): install wheels saved by ruet-weights-q3vl4b
import glob, subprocess, sys
whl = glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
print(len(whl), "wheels")
if whl:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)  # peft rejects torchao<0.16
import os; os.environ["HF_HUB_OFFLINE"] = "1"
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "GPUs", torch.cuda.device_count())
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile stack.py
{{file:stack.py}}

# %% 3. locate offline model weights
import glob, os
MODELS = {}
for f in glob.glob("/kaggle/input/**/RUET_MODEL_NAME.txt", recursive=True):
    name = open(f).read().strip()
    MODELS["q3vl8b" if "8B" in name else "q3vl4b"] = os.path.dirname(f)
print(MODELS)
assert set(MODELS) == {"q3vl8b", "q3vl4b"}, "attach ruet-weights-q3vl8b and ruet-weights-q3vl4b as inputs"
N_TRAIN = 1000  # stratified train questions for fitting the stacker

# %% 4. Qwen3-VL-8B on test, then train subset; write a fallback submission as soon as 8B is done
!python vlm_score.py --model {MODELS['q3vl8b']} --split test --out te_q3vl8b.csv --submission submission_8b_only.csv
!python vlm_score.py --model {MODELS['q3vl8b']} --split train --n {N_TRAIN} --out tr_q3vl8b.csv
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
!python stack.py --data "{DATA}" --train-csvs tr_q3vl8b.csv --test-csvs te_q3vl8b.csv --out submission.csv

# %% 5. Qwen3-VL-4B on the same questions
!python vlm_score.py --model {MODELS['q3vl4b']} --split test --out te_q3vl4b.csv
!python vlm_score.py --model {MODELS['q3vl4b']} --split train --n {N_TRAIN} --out tr_q3vl4b.csv

# %% 6. final stack: 8B + 4B + text prior -> submission.csv
!python stack.py --data "{DATA}" --train-csvs tr_q3vl8b.csv,tr_q3vl4b.csv --test-csvs te_q3vl8b.csv,te_q3vl4b.csv --out submission.csv
!head -3 submission.csv && wc -l submission.csv
