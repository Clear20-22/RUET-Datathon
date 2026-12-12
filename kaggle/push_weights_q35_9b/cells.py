# %% download Qwen3.5-9B weights (Apache-2.0) into this notebook's output
import os, subprocess, json, shutil
from huggingface_hub import snapshot_download
repo = "Qwen/Qwen3.5-9B"
dst = "/kaggle/working/Qwen3.5-9B"
snapshot_download(repo, local_dir=dst)
shutil.rmtree(os.path.join(dst, ".cache"), ignore_errors=True)
open(os.path.join(dst, "RUET_MODEL_NAME.txt"), "w").write(repo + "\n")
print(subprocess.run(["du", "-sh", dst], capture_output=True, text=True).stdout)
print(sorted(os.listdir(dst)))
