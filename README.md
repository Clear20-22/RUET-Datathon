# RUET CSE Fest 2K27 Datathon (অন্বেষণ): Bangla Visual MCQ

Private working repository. [NEXT_STEPS.md](NEXT_STEPS.md): what is running, every measured result. [PLAN.md](PLAN.md): team plan (Bangla).

## Layout
| Path | What |
|---|---|
| `analysis/` | Dataset EDA, blind baselines, Step A and holdout analyses |
| `kaggle/` | `vlm_score.py` (VLM letter scoring), `train_lora.py` (LoRA fine-tune), `stack.py` (stacking), `kb.py` (Wikipedia retrieval), `push_*` (Kaggle notebooks, built with `tools/mknb.py`) |
| `knowledge/` | Offline knowledge base from Bangla Wikipedia (split parts) and its download script |
| `results_*`, `submissions/` | Validation, holdout and test outputs from Kaggle runs; submitted CSVs |
| `data/` | Competition dataset as a zip split into 90 MB parts |
| `competition_pages/` | Competition rules and description (Kaggle API) |

## Restore the dataset and knowledge base
```sh
cat data/ruet-dataset.zip.part-* > data/ruet-dataset.zip
(cd data && shasum -a 256 -c ruet-dataset.zip.sha256)
unzip -q data/ruet-dataset.zip          # -> ruet-cse-fest-2-k-27-datathon/

cat knowledge/kb_leads.parquet.part-* > knowledge/kb_leads.parquet
```

The competition data is for this competition only and must not be redistributed: keep this repository private.
Knowledge base source: Wikipedia contributors, Bangla Wikipedia (CC BY-SA 4.0), via `wikimedia/wikipedia` 20231101.bn.
