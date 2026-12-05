#!/usr/bin/env python3
"""LoRA fine-tune of a Qwen-VL model for the Bangla image MCQ task (single T4, fp16).

The training objective matches how we score at inference: the prompt is exactly the
vlm_score.py prompt, and the loss is cross-entropy over the five letter logits
(A-E) at the answer position. Options are shuffled every time an example is seen, so
the model cannot learn a letter-position bias, and the shuffle doubles as augmentation.

Only the language-model linear layers get LoRA; the vision tower stays frozen.
After every epoch the adapter is saved and evaluated on the holdout ids, writing the
same CSV format as vlm_score.py (so stack.py can use it).

  python train_lora.py --model DIR --holdout-ids holdout_ids.txt --out lora_q3vl4b
"""
import argparse
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from vlm_score import LETTERS, SYSTEM, build_prompt, find_data_dir, letter_token_ids, load_image, load_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--holdout-ids", required=True, help="ids NOT used for training (evaluated each epoch)")
    ap.add_argument("--out", required=True, help="output dir; adapters go to OUT/epoch{k}")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--train-max-pixels", type=int, default=768 * 28 * 28)
    ap.add_argument("--eval-max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--limit", type=int, default=0, help="debug: only this many train examples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data_dir = find_data_dir(args.data)
    df = load_rows(data_dir, "train", 0, 0)
    hold = set(open(args.holdout_ids).read().split())
    tr, ho = df[~df["id"].isin(hold)].reset_index(drop=True), df[df["id"].isin(hold)].reset_index(drop=True)
    if args.limit:
        tr = tr.sample(args.limit, random_state=0).reset_index(drop=True)
    print(f"train {len(tr)}  holdout {len(ho)}")

    t_load = time.time()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa")
    ids = letter_token_ids(processor.tokenizer)
    model.config.use_cache = False
    print(f"model loaded in {time.time() - t_load:.0f}s", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # deprecated alias, still works in 5.x
    cfg = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, cfg)  # adapters are kept in fp32 (autocast_adapter_dtype)
    model.print_trainable_parameters()
    dev = next(model.parameters()).device

    def inputs_for(r, order, max_pixels):
        img = load_image(os.path.join(data_dir, r.image), max_pixels)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": build_prompt(r.question_bn, [r.options_bn[j] for j in order])}]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return processor(text=[text], images=[img], return_tensors="pt").to(dev)

    def letter_logits(inputs):
        with torch.autocast("cuda", dtype=torch.float16):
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

    best = (-1, None)
    step = 0
    model.train()
    for ep in range(1, args.epochs + 1):
        order_idx = np.random.permutation(len(tr))
        t0, run_loss, run_ok, n_seen, skipped = time.time(), 0.0, 0, 0, 0
        for k, i in enumerate(order_idx, 1):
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
            if k % 100 == 0 or k == len(order_idx):
                el = time.time() - t0
                print(f"ep{ep} {k}/{len(tr)}  loss {run_loss / max(n_seen, 1):.4f}  train-acc {run_ok / max(n_seen, 1):.3f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}  {el / k:.2f}s/ex  eta {el / k * (len(tr) - k) / 60:.0f} min  "
                      f"skipped {skipped}", flush=True)
                run_loss, run_ok, n_seen = 0.0, 0, 0
        ad = os.path.join(args.out, f"epoch{ep}")
        model.save_pretrained(ad)
        acc = evaluate(f"epoch{ep}")
        if acc > best[0]:
            best = (acc, ad)
    open(os.path.join(args.out, "BEST.txt"), "w").write(f"{best[1]}\t{best[0]:.4f}\n")
    print(f"\nBEST {best[1]}  holdout acc {best[0]:.4f}")


if __name__ == "__main__":
    main()
