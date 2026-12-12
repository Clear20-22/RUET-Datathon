# %% 1. offline setup (Internet OFF): wheels from the private dataset ruet-wheels-g4 (transformers 5.26, bitsandbytes, peft)
# SPEED TEST for a Gemma-4-31B-it QLoRA fine-tune on 2x T4: 100 training steps-worth of examples, no evaluation.
# Questions: does training run (memory, finite loss, no skips), and how many s/example? Inference was 3.9 s/q with
# 4-bit matmuls in fp16 and the rest in bf16; training uses the same setup (train_lora.py --bnb-compute fp16).
import glob, subprocess, sys, time, os
NB_START = time.time()
whl = glob.glob("/kaggle/input/**/*.whl", recursive=True)
print(len(whl), "wheels:", sorted(os.path.basename(w) for w in whl))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *whl], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["USE_HUB_KERNELS"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch, transformers, bitsandbytes, peft
print("torch", torch.__version__, "transformers", transformers.__version__, "bnb", bitsandbytes.__version__,
      "peft", peft.__version__, "GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() == 2, "needs GPU T4 x2"

# %% 2. scripts
%%writefile vlm_score.py
{{file:vlm_score.py}}

# %%
%%writefile train_lora.py
{{file:train_lora.py}}

# %% 3. model: copy from /kaggle/input to local disk (random reads from the input mount are slow)
import shutil
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.dirname([f for f in glob.glob("/kaggle/input/**/config.json", recursive=True) if "31b" in f.lower()][0])
t, M = time.time(), "/tmp/gemma-4-31b-it"
os.makedirs(M, exist_ok=True)
files = [f for f in os.listdir(SRC) if os.path.isfile(f"{SRC}/{f}")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: shutil.copyfile(f"{SRC}/{f}", f"{M}/{f}"), files))
print(f"copied {len(files)} files in {time.time() - t:.0f}s")

def run(cmd, log):
    p = subprocess.Popen(cmd, shell=True, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    def last():
        ls = [x for x in open(log, errors="replace").read().replace("\r", "\n").splitlines() if x.strip()]
        return ls[-1][:250] if ls else ""
    t = time.time()
    while p.poll() is None:
        time.sleep(60)
        print(f"[{(time.time() - t) / 60:.0f} min] {last()}", flush=True)
    lines = open(log, errors="replace").read().splitlines()
    print("\n".join(l for l in lines if any(k in l for k in ["trainable", "LoRA on", "loaded", "ep1 ", "skip", "Error", "error"]))[-4000:])
    if p.returncode:
        print("\n".join(lines[-40:]))
    print(f"--> rc {p.returncode}, {(time.time() - t) / 60:.0f} min", flush=True)
    return p.returncode, lines

# %% 4. QLoRA training speed: fp16 4-bit matmuls (fast path); if that fails, the bf16 path for comparison
base = (f"python train_lora.py --model {M} --load-4bit --dtype bf16 --device-map auto --max-memory 0:10GiB,1:15GiB "
        f"--epochs 1 --accum 8 --log-every 10")
rc, lines = run(f"{base} --bnb-compute fp16 --limit 100 --out lora_g4_fp16", "train_fp16.log")
bad = rc != 0 or any("skipped" in l and int(l.split("skipped ")[1].split()[0]) >= 5 for l in lines if "ep1 " in l)
if bad:
    run(f"{base} --bnb-compute same --limit 30 --out lora_g4_bf16", "train_bf16.log")
shutil.rmtree(M, ignore_errors=True)
print(f"notebook time {(time.time() - NB_START) / 3600:.2f} h")
