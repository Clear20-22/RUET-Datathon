#!/usr/bin/env python3
"""LoRA fine-tune of a Qwen-VL model for the Bangla image MCQ task (Kaggle T4, fp16).

The training objective matches how we score at inference: the prompt is exactly the
vlm_score.py prompt, and the loss is cross-entropy over the five letter logits
(A-E) at the answer position. Options are shuffled every time an example is seen, so
the model cannot learn a letter-position bias, and the shuffle doubles as augmentation.

Only the language-model linear layers get LoRA; the vision tower stays frozen.
After every epoch the adapter and the full training state are saved to OUT/epoch{k}, and
the adapter is evaluated on the holdout ids (if given), writing the same CSV format as
vlm_score.py (so stack.py can use it).

  4B, one GPU:            python train_lora.py --model DIR --holdout-ids holdout_ids.txt --out lora_q3vl4b
  8B, split over 2 GPUs:  ... --device-map auto --stop-after 1         (epoch 1 of 2 in this session)
  next session:           ... --device-map auto --resume PREV/lora_q3vl8b/epoch1
  all train data:         (omit --holdout-ids; no evaluation, BEST = last epoch)
  Wikipedia context:      ... --kb kb_leads.parquet   (same snippets as vlm_score.py --kb)
  epoch longer than a session: ... --deadline UNIX_TIME --save-every 200  (stops cleanly mid-epoch, saving OUT/partial)
  next session:           ... --resume PREV/lora_x/partial   (continues the same epoch at the next example)
"""
import argparse
import glob
import math
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

from vlm_score import LETTERS, SYSTEM, build_prompt, find_data_dir, gpu_stats, letter_token_ids, load_image, load_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--holdout-ids", default=None, help="ids NOT used for training (evaluated each epoch); omit to train on all")
    ap.add_argument("--out", required=True, help="output dir; adapters go to OUT/epoch{k}")
    ap.add_argument("--epochs", type=int, default=2, help="total epochs (sets the LR schedule)")
    ap.add_argument("--stop-after", type=int, default=0, help="end this session after this epoch (resume later with --resume)")
    ap.add_argument("--resume", default=None, help="an OUT/epoch{k} folder of an earlier session: continue with epoch k+1; "
                    "or an OUT/partial folder: continue that epoch where it stopped")
    ap.add_argument("--deadline", type=float, default=0,
                    help="unix time: stop mid-epoch at the last optimizer step before it and save OUT/partial")
    ap.add_argument("--save-every", type=int, default=0, help="also save OUT/partial every N examples (crash safety)")
    ap.add_argument("--no-eval", action="store_true", help="skip the end-of-epoch holdout evaluation (score it later)")
    ap.add_argument("--device-map", default="0", help="'0' = one GPU; 'auto' = split the model over all visible GPUs (8B on T4)")
    ap.add_argument("--kb", default=None, help="kb_leads.parquet: add Wikipedia snippets to the prompt, as vlm_score.py --kb")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--train-max-pixels", type=int, default=768 * 28 * 28)
    ap.add_argument("--eval-max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--limit", type=int, default=0, help="debug: only this many train examples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100, help="progress line every N examples")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16",
                    help="model dtype; bf16 for Gemma-4 (fp16 overflows in its norms/residuals). bf16 runs without autocast")
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA: nf4 base weights (vision + embeddings stay unquantized)")
    ap.add_argument("--bnb-compute", choices=["same", "fp16"], default="same",
                    help="with --load-4bit: dtype of the 4-bit matmuls ('fp16' + --dtype bf16 = fast T4 tensor cores, as vlm_score.py)")
    ap.add_argument("--max-memory", default="", help="with --device-map auto, e.g. '0:10GiB,1:15GiB' (room for activations on GPU0)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data_dir = find_data_dir(args.data)
    df = load_rows(data_dir, "train", 0, 0)
    hold = set(open(args.holdout_ids).read().split()) if args.holdout_ids else set()
    tr, ho = df[~df["id"].isin(hold)].reset_index(drop=True), df[df["id"].isin(hold)].reset_index(drop=True)
    if args.limit:
        tr = tr.sample(args.limit, random_state=0).reset_index(drop=True)
    print(f"train {len(tr)}  holdout {len(ho)}  kb {bool(args.kb)}  device_map {args.device_map}")

    ctx = {}
    if args.kb:  # snippets depend only on the question and the option texts, so compute them once, in original option order
        from kb import KB
        kb, t = KB(args.kb), time.time()
        ctx = {r.id: kb.contexts(r.question_bn, list(r.options_bn)) for r in df.itertuples(index=False)}
        print(f"kb contexts for {len(ctx)} questions in {time.time() - t:.0f}s; "
              f"questions with >=2 snippets {np.mean([sum(map(bool, c)) >= 2 for c in ctx.values()]):.3f}", flush=True)

    t_load = time.time()
    processor = AutoProcessor.from_pretrained(args.model)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    extra = {}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16 if args.bnb_compute == "fp16" else dtype,
            llm_int8_skip_modules=["visual", "vision_tower", "embed_vision", "multi_modal_projector", "embed_tokens", "lm_head"])
    if args.max_memory:
        extra["max_memory"] = {int(k) if k.isdigit() else k: v for k, v in (x.split(":") for x in args.max_memory.split(","))}
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa",
        device_map="auto" if args.device_map == "auto" else {"": int(args.device_map) if args.device_map.isdigit() else args.device_map},
        use_kernels=False, **extra)  # no Hub kernels: offline they raise, and inference must match training
    ids = letter_token_ids(processor.tokenizer)
    model.config.use_cache = False
    print(f"model loaded in {time.time() - t_load:.0f}s  {gpu_stats()}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # deprecated alias, still works in 5.x
    cfg = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
                       r"|in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)")  # last four: Qwen3.5 linear-attention layers
    model = get_peft_model(model, cfg)  # adapters are kept in fp32 (autocast_adapter_dtype)
    model.print_trainable_parameters()
    import collections
    print("LoRA on:", dict(collections.Counter(n.split(".")[-1] for n, m in model.named_modules() if hasattr(m, "lora_A"))))
    dev = model.get_input_embeddings().weight.device  # inputs go where the embeddings are (cuda:0 when split)

    def inputs_for(r, order, max_pixels):
        img = load_image(os.path.join(data_dir, r.image), max_pixels)
        c = ctx.get(r.id)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": build_prompt(r.question_bn, [r.options_bn[j] for j in order],
                                                                               [c[j] for j in order] if c else None)}]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)  # Qwen3.5+: answer directly; ignored by Qwen3-VL
        inputs = processor(text=[text], images=[img], return_tensors="pt").to(dev)
        for k, v in inputs.items():  # pixel_values come as fp32; Gemma-4 does not cast them (Qwen does it itself)
            if torch.is_floating_point(v):
                inputs[k] = v.to(dtype)
        return inputs

    def letter_logits(inputs):
        # fp16: autocast as before. bf16: no autocast, so the 4-bit matmuls keep their own (fp16) compute dtype
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.dtype == "fp16"):
            out = model(**inputs, logits_to_keep=1)
        return out.logits[0, -1, ids].float()

    def evaluate(tag):
        model.eval()
        rows, t0 = [], time.time()
        with torch.inference_mode():
            for r in ho.itertuples(index=False):
                lp = torch.log_softmax(letter_logits(inputs_for(r, list(range(5)), args.eval_max_pixels)), -1).cpu().numpy()
                rows.append({"id": r.id, "qtype": r.qtype, **{f"lp_{L}": lp[j] for j, L in enumerate(LETTERS)},
                             "pred": LETTERS[int(lp.argmax())], "answer": r.answer})
        res = pd.DataFrame(rows)
        path = os.path.join(args.out, f"holdout_{tag}.csv")
        res.to_csv(path, index=False)
        acc = (res.pred == res.answer).mean()
        print(f"\n[{tag}] HOLDOUT ACCURACY {acc:.4f} (n={len(res)}, {time.time() - t0:.0f}s)  -> {path}")
        print((res.pred == res.answer).groupby(res.qtype).agg(["mean", "count"]).round(3)
              .sort_values("count", ascending=False).to_string())
        print("pred letter dist:", res.pred.value_counts(normalize=True).reindex(list(LETTERS)).round(3).to_dict(), flush=True)
        model.train()
        return acc

    os.makedirs(args.out, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:  # GradScaler needs fp32 master weights for the trainable (LoRA) params
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    total = args.epochs * math.ceil(len(tr) / args.accum)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    best = (-1.0, None)  # (holdout acc, epoch folder name)
    resume_pos, resume_order = 0, None

    def save_state(ad, ep, **extra):
        model.save_pretrained(ad)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "epoch": ep, "best": list(best),
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(), **extra},
                   os.path.join(ad, "trainer_state.pt"))
    step, start = 0, 1
    if args.resume:
        res = set_peft_model_state_dict(model, load_file(os.path.join(args.resume, "adapter_model.safetensors")))
        assert not res.unexpected_keys, f"adapter does not fit this model: {res.unexpected_keys[:3]}"
        st = torch.load(os.path.join(args.resume, "trainer_state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        step, start, best = st["step"], st["epoch"] + 1, tuple(st["best"])
        if "pos" in st:  # mid-epoch checkpoint: same epoch, same example order, continue after example `pos`
            start, resume_pos, resume_order = st["epoch"], st["pos"], np.array(st["order"])
        np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        # copy the earlier epochs (adapters + holdout CSVs) so this run's output is self-contained for BEST.txt
        prev = os.path.dirname(os.path.abspath(args.resume))
        for d in glob.glob(os.path.join(prev, "epoch*")):
            if not os.path.exists(os.path.join(args.out, os.path.basename(d))):
                shutil.copytree(d, os.path.join(args.out, os.path.basename(d)))
        for f in glob.glob(os.path.join(prev, "holdout_*.csv")):
            shutil.copy(f, args.out)
        print(f"resumed from {args.resume}: epoch {st['epoch']} " + (f"at example {resume_pos}" if resume_pos else "done")
              + f", optimizer step {step}, best so far {best}", flush=True)

    last = args.stop_after or args.epochs
    model.train()
    for ep in range(start, last + 1):
        first = 0
        if resume_pos and ep == start:
            order_idx, first = resume_order, resume_pos
            assert len(order_idx) == len(tr), "train set differs from the checkpoint's"
        else:
            order_idx = np.random.permutation(len(tr))
        t0, run_loss, run_ok, n_seen, skipped, since_save = time.time(), 0.0, 0, 0, 0, 0
        for k, i in enumerate(order_idx, 1):
            if k <= first:
                continue
            since_save += 1
            r = tr.iloc[i]
            perm = list(np.random.permutation(5))  # shown position -> original option
            target = perm.index(LETTERS.index(r.answer))
            try:
                lg = letter_logits(inputs_for(r, perm, args.train_max_pixels))
                loss = F.cross_entropy(lg[None], torch.tensor([target], device=lg.device))
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                scaler.scale(loss / args.accum).backward()
                run_loss += loss.item(); run_ok += int(lg.argmax().item() == target); n_seen += 1
            except RuntimeError as e:  # OOM on a huge image etc.: skip the example
                skipped += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"[skip] {r.id}: {str(e)[:120]}")
                continue
            if k % args.accum == 0 or k == len(order_idx):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                sched.step(); step += 1
                # checkpoints only at optimizer-step boundaries: no half-accumulated gradient is lost
                stop = bool(args.deadline) and time.time() > args.deadline and k < len(order_idx)
                if stop or (args.save_every and since_save >= args.save_every and k < len(order_idx)):
                    ad = os.path.join(args.out, "partial")
                    save_state(ad, ep, pos=k, order=order_idx.tolist())
                    since_save = 0
                    print(f"saved {ad} at ep{ep} {k}/{len(tr)} (optimizer step {step})", flush=True)
                    if stop:
                        open(os.path.join(args.out, "STOPPED.txt"), "w").write(f"ep{ep} {k}/{len(tr)} step {step}\n")
                        print(f"STOPPED before the deadline at ep{ep} {k}/{len(tr)}: resume with --resume {ad}", flush=True)
                        return
            if k % args.log_every == 0 or k == len(order_idx):
                el, done = time.time() - t0, k - first
                print(f"ep{ep} {k}/{len(tr)}  loss {run_loss / max(n_seen, 1):.4f}  train-acc {run_ok / max(n_seen, 1):.3f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}  {el / done:.2f}s/ex  eta {el / done * (len(tr) - k) / 60:.0f} min  "
                      f"skipped {skipped}  {gpu_stats()}", flush=True)
                run_loss, run_ok, n_seen = 0.0, 0, 0
        name = f"epoch{ep}"
        ad = os.path.join(args.out, name)
        model.save_pretrained(ad)
        acc = evaluate(name) if len(ho) and not args.no_eval else float(ep)  # no holdout/eval: the last epoch counts
        if acc > best[0]:
            best = (acc, name)
        save_state(ad, ep)
    if best[1] is None:
        raise SystemExit("no epoch was trained (check --resume / --stop-after / --epochs)")
    open(os.path.join(args.out, "BEST.txt"), "w").write(f"{os.path.join(os.path.basename(args.out), best[1])}\t{best[0]:.4f}\n")
    print(f"\nBEST {best[1]}  holdout acc {best[0]:.4f}" + ("" if len(ho) else " (no holdout: last epoch)"))
    if last < args.epochs:
        print(f"stopped after epoch {last} of {args.epochs}: resume with --resume {os.path.join(args.out, f'epoch{last}')}")


if __name__ == "__main__":
    main()
