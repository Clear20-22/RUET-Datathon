"""Build a Kaggle .ipynb from a cells file whose cells are separated by lines '# %%'.
A cell may contain '{{file:NAME}}' which is replaced by the text of kaggle/NAME.
Usage: python tools/mknb.py cells.py out.ipynb"""
import json, os, re, sys
src, out = sys.argv[1], sys.argv[2]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = open(src, encoding="utf-8").read()
text = re.sub(r"\{\{file:([\w.]+)\}\}", lambda m: open(os.path.join(root, m.group(1)), encoding="utf-8").read().rstrip("\n"), text)
cells = [c.strip("\n") for c in re.split(r"^# %%.*$", text, flags=re.M) if c.strip()]
nb = {"cells": [{"cell_type": "code", "execution_count": None, "id": f"cell{i}", "metadata": {}, "outputs": [],
                 "source": c.splitlines(True)} for i, c in enumerate(cells)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{out}: {len(cells)} cells")
