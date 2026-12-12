# %% download Qwen3-VL-4B-Instruct weights (Apache-2.0) into this notebook's output (friend's copy for ruet-final3;
# same repo as jubayerahmedsojib/ruet-weights-q3vl4b, which the LoRA-4B adapter was trained on). Model only, no wheels.
import os, subprocess, shutil
from huggingface_hub import snapshot_download
repo = "Qwen/Qwen3-VL-4B-Instruct"
dst = "/kaggle/working/Qwen3-VL-4B-Instruct"
snapshot_download(repo, local_dir=dst)
shutil.rmtree(os.path.join(dst, ".cache"), ignore_errors=True)
open(os.path.join(dst, "RUET_MODEL_NAME.txt"), "w").write(repo + "\n")
print(subprocess.run(["du", "-sh", dst], capture_output=True, text=True).stdout)
print(sorted(os.listdir(dst)))
