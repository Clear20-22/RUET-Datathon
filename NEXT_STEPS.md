# Runbook: what is running and what to do next

Last updated: 2026-12-08 12:45 (Asia/Dhaka). Compacted on 2026-12-08: old narrative removed, every measured result kept in the tables below. PLAN.md (Bangla) is the team plan; it has not been updated since 6 Dec 01:15.

Deadline **12 Dec 23:59 Dhaka**. GPU quota refreshes **12 Dec 06:00 Dhaka** (00:00 UTC).

## Now
| Item | State |
|---|---|
| Best submission | **Public LB 0.819148** (ref 59465745, 7 Dec 06:28). Gemma-31B zero-shot + LoRA-4B+KB + text stack. Rank 19 at submit time (top 20 go onsite). `ruet-final3` re-made it in ONE 5.52 h session, identical 3947/3947, so it meets the single-session rule. |
| Plan A chunk 1 | `surayajannatmim/ruet-g4-ft-1b` COMPLETE: ep1 0 -> 920/2380, step 115, 3.04 h, 10.7 s/ex, skipped 0. |
| Plan A chunk 2 | `jubayerahmedsojib/ruet-g4-ft-2` **RUNNING since 12:05**, resumed at example 920 / step 115 from dataset `jubayerahmedsojib/ruet-g4-ft-partial1`. Deadline 2.55 h, ends ~14:40, expect ~1640/2380. Waiter bk833pglw reports the end. |
| Plan A chunk 2 result | COMPLETE: 920 -> **1608/2380**, 2.57 h, 11.6 s/ex, skipped 0. Checkpoint copied to friend dataset `surayajannatmim/ruet-g4-ft-partial2` (ready, sizes match); local copies deleted. |
| Quota left until 12 Dec 06:00 | user ~0.3 h after chunk 2, friend ~0.4 h. Nothing else can run before the refresh. |

## Next actions
1. **~14:40 chunk 2 ends.** Check the log: `STOPPED before the deadline at ep1 N/2380`, skipped 0, `lora_g4/partial` ~1.4 GB (adapter 489840816 B, trainer_state ~980 MB).
2. **Before 12 Dec, prepare (no GPU needed):**
   - `kaggle/push_g4_ft3` = copy of `push_g4_ft2` with `CHUNK = 3`, `DEADLINE_H` ~3.5 (only to finish the epoch: ~740 ex x 10.7 s = 2.2 h + ~20 min copy/load), id `...-ft-3`. On the user's account: `kernel_sources ["jubayerahmedsojib/ruet-g4-ft-2"]`, drop the partial1 dataset (the glob `/kaggle/input/**/trainer_state.pt` finds the kernel output). At epoch end train_lora.py saves `lora_g4/epoch1` (no eval, `--no-eval`).
   - The final notebook (`push_final4`, from `push_final3`): fine-tuned Gemma `vlm_score.py --adapter <epoch1> --load-4bit --dtype bf16 --bnb-compute fp16` on holdout (596) + test (3947), LoRA-4B+KB on test, stack fit on the holdout CSVs; write `submission.csv` (stack), `submission_gemma_ft.csv` (fine-tuned Gemma alone). ~6.6 h. The unmerged-LoRA path of `vlm_score.py` is **not yet tested on GPU**: test it with a few questions on the first run that has quota.
   - Decide which account runs chunk 3 + the final. The final3 inputs (`ruet-final3-inputs`, `ruet-weights-q3vl4b`, wheels) are on the **friend's** account. Option A: chunk 3 + final on the user's account (needs those inputs copied to the user's account). Option B: move chunk 2's partial to a friend dataset before 12 Dec, then chunk 3 + final on the friend's account (no transfer on the deadline day). **User chose B (8 Dec 12:50, "ok friend er account e koro").** A would have meant moving the ~9 GB Qwen3-VL-4B weights too.
   - READY: `kaggle/push_g4_ft3` -> `surayajannatmim/ruet-g4-ft-3` (CHUNK 3, DEADLINE_H 3.5, datasets friend wheels + `surayajannatmim/ruet-g4-ft-partial2`). Ends with `lora_g4/epoch1` + BEST.txt.
   - DONE 8 Dec 16:57: `kaggle kernels output jubayerahmedsojib/ruet-g4-ft-2` -> flat folder -> create `surayajannatmim/ruet-g4-ft-partial2` with the friend token. Then the final notebook on the friend account with `kernel_sources` = `ruet-g4-ft-3` + `ruet-weights-q3vl4b`.
- **READY (8 Dec): `kaggle/push_final4` -> `surayajannatmim/ruet-final4`**, kernel_sources `ruet-weights-q3vl4b` + `ruet-g4-ft-3`, datasets wheels + `ruet-final3-inputs`. Order: LoRA-4B+KB test (Gemma copied meanwhile) -> fine-tuned Gemma holdout (prints ACCURACY; go/no-go vs 0.7970) -> test -> `submission.csv` (FT Gemma + 4BKB + text), `submission_robust.csv`, `submission_gemma_ft_text.csv`, `submission_gemma_ft.csv` (argmax). Syntax-checked; stack/argmax step dry-run locally with final3 CSVs (CV 0.8235 reproduced, 3947 rows). Push right after chunk 3 is COMPLETE. Untested on GPU: unmerged LoRA on the 4-bit base (fails within ~1.5 h if broken).
3. **12 Dec 06:00** push chunk 3 at once (night/early pushes start fast). ~08:45 epoch done -> push the final (ends ~15:30).
4. **Decide on the holdout:** fine-tuned Gemma alone vs fine-tuned Gemma + LoRA-4B+KB stack; take the stack only if > ~0.5 pt better. Check the CSV (3947 rows, ids = sample_submission, A-E), then **ask the user before submitting**. Select 2 finals: 0.8191 (final3) + the fine-tuned one. If the fine-tune fails or loses on the holdout, the final stays final3.
5. After qualifying: retrain Gemma on all 2976 questions for the onsite (onsite = fine-tuned Gemma alone: 10k q x ~3.7 s = ~10.3 h in one 12 h session; the stack does not fit). Record everything in PLAN.md for the paper.

## Plan A: Gemma-4-31B QLoRA fine-tune (user OK 7 Dec 13:20, "ok plan A shuru koro")
- Train on the 2380 non-holdout questions; the 596-question holdout is kept to decide ("ok holdout rekhe cholo"). Holdout file md5 `7a6155819f25c734625d5b647ba523a4` (qtype-stratified 20%, random_state 42).
- 1 epoch, lr 1e-4 cosine, LoRA r16 / alpha 32 on 410 language-model linears (122M trainable), accum 8 (298 optimizer steps), train images 768*28*28, no KB. nf4 base, bf16 model, fp16 4-bit matmuls, `--device-map auto --max-memory 0:10GiB,1:15GiB` (GPU mem 11.0 / 10.7 GB).
- One epoch ~7.1 h of training, so it is split into chunks with `--deadline` (stop at the last optimizer step before it, save `lora_g4/partial` + STOPPED.txt), `--save-every 200`, `--resume <dir>` (same order, continues after `pos`). Stop + resume was checked locally: max abs diff 0.0 vs a straight run.
- Chunks: 1 friend `ruet-g4-ft-1b` 0-920 done; 2 user `ruet-g4-ft-2` 920-~1640 running; 3 after the refresh ~1640-2380.
- Declined: training on Masum's account (rashidujjamanmasum) - not a registered teammate. friend2/friend3 accounts are never used for RUET.

## Submissions (public LB)
| When | What | Holdout (stack CV) | Public LB |
|---|---|---|---|
| 6 Dec 02:04 | `ruet-final` v4: 8B zero-shot + LoRA-4B ep2 + text | 0.7027 | 0.71986 |
| 7 Dec 02:25 | `ruet-final2` v4: LoRA-8B + LoRA-4B+KB + Qwen3.5-9B + text | 0.7567 | 0.773556 |
| 7 Dec 06:28 | Gemma-31B fp16 + LoRA-4B+KB + text (PART A + B; = final3) | 0.8235 | **0.819148** |

Leaderboard 7 Dec 06:30: 1st 0.874, 18th 0.8197, 20th 0.8105.

## Holdout results (596 q)
| Model | Holdout | Speed / note |
|---|---|---|
| Qwen3-VL-4B zero-shot / + KB | 0.5587 / 0.5906 | |
| Qwen3-VL-4B LoRA ep1 / ep2 / ep2 + KB | 0.6661 / 0.6862 / 0.6930 | fine-tuning +13 pt over zero-shot |
| Qwen3-VL-8B zero-shot / + KB | 0.6107 / 0.6409 | |
| Qwen3-VL-8B LoRA ep1 / ep2 | 0.7030 / 0.7097 | 5.1 s/ex training |
| Qwen3-VL-30B-A3B AWQ (vLLM) / + KB | 0.6779 / 0.6980 | 1.3 s/q |
| Qwen3-VL-32B AWQ (vLLM) / + KB | 0.6762 / 0.6862 | 3.0 s/q; below LoRA-8B, so no 32B fine-tune |
| Qwen3.5-9B zero-shot (fp16) | 0.6980 | 1.51 s/q |
| Qwen3.5-4B zero-shot | 0.6057 | |
| Qwen3.8-27B bnb-4bit zero-shot | 0.6946 | 4.17 s/q |
| Gemma-4-12B zero-shot (bf16) | 0.5453 | fp16 overflows (0.2198) |
| **Gemma-4-31B zero-shot, nf4, bf16 / fp16 compute** | 0.7903 / **0.7970** | 15.15 / 3.6-3.9 s/q; fp16 overflow redo 0/3947 |

Gemma-31B bf16 per qtype: which 0.782, what 0.848, other 0.707, ocr 0.829, count 0.733, district 0.214.

Stacks (logistic regression on letter log-probs, 5x5 CV; "+ text" = text prior):
- LoRA-4B ep2 + text 0.6970; + 8B zero-shot 0.7027 (8B weight 0.086, below the +1 rule)
- 8B-LoRA2 + LoRA-4B+KB + text 0.7436; + Qwen3.5-9B 0.7567; + Qwen3.8-27B 0.7651; + 30B-A3B-KB + 32B-KB 0.7547
- KB: 8B + LoRA-4B + text 0.7023 -> 0.7208 with KB (passes the +1 rule)
- Gemma fp16 + LoRA-4B+KB + text **0.8235** (no text 0.8205); Gemma + text 0.8003; Gemma + LoRA-8B 0.8191; Gemma + 4BKB + 8B + Q9B 0.8312 (bf16 Gemma: up to 0.8346)
- Qwen3.5-9B full-data LoRA (2 ep, train-acc 0.855) has no holdout, so it was never stacked.

## Ruled out (for the paper)
- vLLM 0.34 on T4: Qwen3.5/3.6 (flashinfer JIT link error), Gemma-4-12B (KV cache too small), Gemma-4-26B-A4B AWQ (MoE kernel needs 96 KB shared memory, T4 has 64 KB). Qwen3-VL works in vLLM.
- MoE models (Qwen4-35B-A3B, Gemma-4-26B-A4B, Qwen3.6-35B-A3B, Inkling-2-Mini) do not fit 2x T4 with transformers 5.26 + bnb (fused experts stay bf16).
- Gemma-4 needs fp32->bf16 pixel_values cast; the unsloth bnb-4bit 31B fails in the vision `input_proj` (use `google/gemma-4-31B-it` + nf4 at load).
- Option-permutation TTA, Muse-Glimmer-30B screen (`push_screen5`): prepared, never run.
- Train/test overlap: 0 identical images (md5); 355 test questions share text with train; no exploitable leak.

## Kaggle resources
- Competition `ruet-cse-fest-2-k-27-datathon`. Gemma from Kaggle Models `google/gemma-4/transformers/gemma-4-31b-it/1` (62.5 GB, copy to /tmp ~11 min, load ~4-6 min).
- Wheels (transformers 5.26, peft 0.21.2, bnb 0.50.2, accelerate 1.16, hf_hub 2.6; torch 2.11 cu130 is preinstalled): `jubayerahmedsojib/ruet-wheels-g4`, `surayajannatmim/ruet-wheels-g4`.
- Friend account: `ruet-final3-inputs` (LoRA-4B ep2 adapter, kb_leads.parquet, holdout ids, ho_g4.csv, ho_l4kb.csv), notebook `ruet-weights-q3vl4b` (HF Qwen3-VL-4B-Instruct), `ruet-final3` (best pipeline), `ruet-g4-ft-1b` (chunk 1 output).
- User account: `ruet-g4-ft-partial1` (chunk 1 checkpoint), `ruet-lora-q3vl8b-adapter`, `ruet-kb-bnwiki-leads`, `ruet-g4-ft-2` (chunk 2).
- Local copies: `submissions/final3_v1/` (final3 CSVs + logs), `submissions/g4_l4kb_split/` (submitted file, te_g4.csv, ho_g4.csv), `submissions/final2_v4/` (l4kb, l8b, q35_9b holdout/test CSVs).

## How to
- Friend account: prefix `KAGGLE_API_TOKEN=$HOME/.kaggle_friend/access_token`. Never write it to `~/.kaggle/access_token`, never print or commit it.
- Live log: `timeout 40 kaggle kernels logs -f owner/slug > file`. Status: `kaggle kernels status owner/slug`. Quota: `kaggle quota`.
- Build a notebook: `cd kaggle && python3 tools/mknb.py push_X/cells.py push_X/<name>.ipynb` (`# %%` separates cells, `{{file:NAME}}` includes `kaggle/NAME`). Push: `kaggle kernels push -p push_X`.
- The CLI cannot cancel a run; the user cancels in the browser.
- Queue: pushes ~23:00-06:30 Dhaka start at once; daytime pushes can wait hours. A slug stuck in QUEUED stays stuck: cancel it and push under a NEW slug (ft-1 sat 10 h, ft-1b started at once).
- Move a checkpoint between accounts: `kaggle kernels output` (friend token) -> flat folder + `dataset-metadata.json` -> `kaggle datasets create -p` (1.4 GB: ~25 min down, ~5 min up).
- Local stack: `uv run --with pandas,scikit-learn,numpy python kaggle/stack.py ...`.
- `ls` is aliased to `eza` (hung once in a pipeline): use `/bin/ls`.

## Standing rules
- Reply to the user in Bangla.
- Every Kaggle run keeps both T4s busy (split ids, two jobs, or one model over both GPUs).
- Training and inference on Kaggle only; final inference offline, in ONE 12 h session. Training may span sessions only on registered team members' accounts (user + `surayajannatmim`).
- **Every submission needs the user's OK.**
- Don't push extra runs on an account while another run is going there, unless the user agrees.
- Commits only when the user asks, in the user's name, no Claude co-author. Repo private. Team merge is done: don't mention it.

## Not committed yet
`kaggle/train_lora.py` (`--deadline`, `--save-every`, mid-epoch `--resume`, `--load-4bit`, `--bnb-compute`, `--max-memory`, `--dtype bf16`, `--no-eval`), `kaggle/vlm_score.py` (`--adapter` unmerged with 4-bit, `--bnb-compute`, `--deadline`, `--template-kwargs`, `--answer-prefix`), `kaggle/kb.py`, all new `kaggle/push_*` folders, `submissions/*`, `competition_pages/pages_2026-12-07.txt`, PLAN.md, this file.
