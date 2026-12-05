# %% download Qwen3-VL-8B-Instruct weights (Apache-2.0) into this notebook's output
import os, subprocess, json, shutil
from huggingface_hub import snapshot_download
repo = "Qwen/Qwen3-VL-8B-Instruct"
dst = "/kaggle/working/Qwen3-VL-8B-Instruct"
snapshot_download(repo, local_dir=dst)
shutil.rmtree(os.path.join(dst, ".cache"), ignore_errors=True)
open(os.path.join(dst, "RUET_MODEL_NAME.txt"), "w").write(repo + "\n")
print(subprocess.run(["du", "-sh", dst], capture_output=True, text=True).stdout)
print(sorted(os.listdir(dst)))
