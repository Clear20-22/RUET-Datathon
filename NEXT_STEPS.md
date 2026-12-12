# Runbook: what is running and what to do next

Last updated: 2026-12-12 23:10 (Asia/Dhaka). PLAN.md (Bangla) is the team plan.

Deadline **12 Dec 23:59 Dhaka**. GPU quota refreshes 19 Dec 06:00 (both accounts ~20 h left).

## Now (12 Dec 23:10) - qualifier done
| Item | State |
|---|---|
| **Best submission** | **Public LB 0.847011** (12 Dec 23:00). `surayajannatmim/ruet-final4` `submission.csv`: fine-tuned Gemma + LoRA-4B+KB + text stack (holdout CV 0.8389), one Kaggle session 6.59 h, Internet off. Identical to the local preview from the user-account outputs. Copy in `submissions/final4_friend/`. |
| Fine-tuned Gemma alone | Public LB 0.822188 (12 Dec 21:10). `jubayerahmedsojib/ruet-final4-gemma`, 4.57 h. Holdout 0.8188 (user `ruet-g4ft-holdout` and friend final4 agree). Copy in `submissions/final4_me/`. |
| Final selection | User to tick 0.8470 + 0.8222 on the Kaggle Submissions page. |
| Holdout per qtype (FT vs zero-shot) | which 0.812/0.789, what 0.894/0.857, other 0.659/0.707, ocr 0.886/0.800, district 0.143/0.214 (n=14), who 0.8/0.9 (n=10). Stack lifts `other` to 0.78. 27 fixed, 14 broken. |
| Not used | Stack + LoRA-8B: CV 0.8440 (+0.5, within noise; LoRA-8B test output is from another session, breaks the single-session claim). |

## Next (after 15 Dec list)
1. Onsite registration 15-20 Dec (BDT 2,500). Keep every Kaggle notebook (run evidence).
2. Hidden test up to 10k q in 12 h: FT-Gemma alone needs ~10.8 h at 3.9 s/q, so the onsite package must be faster (two model copies, one per GPU, or a smaller second model).
3. Retrain Gemma on all 2976 (2 epochs if quota allows). Test OCR model, higher `--max-pixels`, Bangladesh district/landmark KB used when confidence < 0.7.
4. Paper, slides (<=20), README, citations (Wikipedia KB).

## Plan A: Gemma-4-31B QLoRA fine-tune (user OK 7 Dec 13:20) - DONE, holdout 0.8188
- Train on the 2380 non-holdout questions; the 596-question holdout is kept to decide ("ok holdout rekhe cholo"). Holdout file md5 `7a6155819f25c734625d5b647ba523a4` (qtype-stratified 20%, random_state 42).
- 1 epoch, lr 1e-4 cosine, LoRA r16 / alpha 32 on 410 language-model linears (122M trainable), accum 8 (298 optimizer steps), train images 768*28*28, no KB. nf4 base, bf16 model, fp16 4-bit matmuls, `--device-map auto --max-memory 0:10GiB,1:15GiB` (GPU mem 11.0 / 10.7 GB).
- One epoch ~7.1 h of training, so it is split into chunks with `--deadline` (stop at the last optimizer step before it, save `lora_g4/partial` + STOPPED.txt), `--save-every 200`, `--resume <dir>` (same order, continues after `pos`). Stop + resume was checked locally: max abs diff 0.0 vs a straight run.
- Chunks: `ruet-g4-ft-1b` (friend) 0-920, 3.04 h; `ruet-g4-ft-2` (user) 920-1608, 2.57 h; `ruet-g4-ft-3` (friend) / `-3c` (user) 1608-2380. Skipped 0.
- Declined: training on Masum's account (rashidujjamanmasum) - not a registered teammate. friend2/friend3 accounts are never used for RUET.

## Submissions (public LB)
| When | What | Holdout (stack CV) | Public LB |
|---|---|---|---|
| 6 Dec 02:04 | `ruet-final` v4: 8B zero-shot + LoRA-4B ep2 + text | 0.7027 | 0.71986 |
| 7 Dec 02:25 | `ruet-final2` v4: LoRA-8B + LoRA-4B+KB + Qwen3.5-9B + text | 0.7567 | 0.773556 |
| 7 Dec 06:28 | Gemma-31B fp16 + LoRA-4B+KB + text (PART A + B; = final3) | 0.8235 | 0.819148 |
| 12 Dec 21:10 | `ruet-final4-gemma`: fine-tuned Gemma alone | 0.8188 | 0.822188 |
| 12 Dec 23:00 | `ruet-final4`: fine-tuned Gemma + LoRA-4B+KB + text | 0.8389 | **0.847011** |
| 12 Dec 23:05 | `ruet-final4` robust: fine-tuned Gemma + LoRA-4B+KB, no text | 0.8322 | 0.841438 |
| 12 Dec 23:05 | `ruet-final4`: fine-tuned Gemma + text | 0.8326 | 0.825227 |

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
| Gemma-4-31B zero-shot, nf4, bf16 / fp16 compute | 0.7903 / 0.7970 | 15.15 / 3.6-3.9 s/q; fp16 overflow redo 0/3947 |
| **Gemma-4-31B QLoRA 1 epoch (2380 q), nf4, fp16 compute** | **0.8188** | 3.9 s/q; +2.2 pt over zero-shot |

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
- Friend account: `ruet-final3-inputs` (LoRA-4B ep2 adapter, kb_leads.parquet, holdout ids, ho_g4.csv, ho_l4kb.csv), notebooks `ruet-weights-q3vl4b` (Qwen3-VL-4B), `ruet-final3`, `ruet-g4-ft-1b`, `ruet-g4-ft-3` (epoch1 adapter), `ruet-final4`; dataset `ruet-g4-ft-partial2`.
- User account: `ruet-g4-ft-partial1`, `ruet-lora-q3vl8b-adapter`, `ruet-kb-bnwiki-leads`, notebooks `ruet-g4-ft-2`, `ruet-g4-ft-3c` (epoch1 adapter), `ruet-final4-gemma`, `ruet-g4ft-holdout`.
- Local: `submissions/final3_v1/` (final3 CSVs incl. te_l4kb.csv), `submissions/g4_l4kb_split/` (ho_g4.csv, te_g4.csv), `submissions/final2_v4/` (ho_l4kb.csv, l8b, q35_9b).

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

## Git
All code committed and pushed 12 Dec (0e5aee3). Later changes: README.md, PLAN.md, this file.
