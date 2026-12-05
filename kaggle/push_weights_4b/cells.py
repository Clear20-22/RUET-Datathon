# %% download Qwen3-VL-4B-Instruct weights (Apache-2.0) into this notebook's output
import os, subprocess, json, shutil
from huggingface_hub import snapshot_download
repo = "Qwen/Qwen3-VL-4B-Instruct"
dst = "/kaggle/working/Qwen3-VL-4B-Instruct"
snapshot_download(repo, local_dir=dst)
shutil.rmtree(os.path.join(dst, ".cache"), ignore_errors=True)
open(os.path.join(dst, "RUET_MODEL_NAME.txt"), "w").write(repo + "\n")
print(subprocess.run(["du", "-sh", dst], capture_output=True, text=True).stdout)
print(sorted(os.listdir(dst)))
# %% offline wheels: exactly the packages `pip install -U transformers accelerate` changes on this image
import subprocess, json, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate",
                "--report", "/tmp/report.json"], check=True)
pk = [f"{i['metadata']['name']}=={i['metadata']['version']}" for i in json.load(open("/tmp/report.json"))["install"]]
print(pk)
subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", "/kaggle/working/wheels", *pk], check=True)
print(sorted(os.listdir("/kaggle/working/wheels")))
import transformers; print("transformers", transformers.__version__)
