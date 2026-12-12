#!/usr/bin/env python3
"""Score the MCQ data with a (quantized) VLM through vLLM, tensor parallel over all GPUs.

Same prompt, image resizing and output CSV (lp_A..lp_E, pred, answer) as vlm_score.py, so the
results drop straight into stack.py. We generate one token restricted to the letters A-E and read
its log-probabilities, renormalized over the five letters.

Example (Kaggle T4 x2):
  python vllm_score.py --model /tmp/Qwen3-VL-32B-Instruct-AWQ --split train --ids-file holdout_ids.txt --out ho_q3vl32b.csv
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd

from vlm_score import LETTERS, SYSTEM, build_prompt, find_data_dir, gpu_stats, load_image, load_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--kb", default=None)
    ap.add_argument("--tp", type=int, default=0, help="tensor parallel size (0 = all GPUs)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--force-fp16", action="store_true",
                    help="lift vLLM's float16 ban for some models (Gemma) on T4, which has no bf16; rows with overflow get uniform probs")
    ap.add_argument("--chunk", type=int, default=50, help="questions per vLLM call (progress + resume)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--submission", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    data_dir = find_data_dir(args.data)
    df = load_rows(data_dir, args.split, args.n, args.seed, args.ids_file)
    done = set(pd.read_csv(args.out)["id"]) if os.path.exists(args.out) else set()
    todo = df[~df["id"].isin(done)].reset_index(drop=True)
    print(f"{len(df)} questions, {len(todo)} to score", flush=True)

    if len(todo):
        processor = AutoProcessor.from_pretrained(args.model)
        tok = processor.tokenizer
        ids = []
        for L in LETTERS:
            t = tok.encode(L, add_special_tokens=False)
            assert len(t) == 1, (L, t)
            ids.append(t[0])

        if args.force_fp16:
            import importlib
            for mod in ["vllm.config.model", "vllm.config", "vllm.transformers_utils.config"]:
                try:
                    m = importlib.import_module(mod)
                except Exception:
                    continue
                for name in dir(m):
                    if "FLOAT16" in name.upper() and "NOT" in name.upper() and isinstance(getattr(m, name), (dict, set)):
                        print(f"force-fp16: clearing {mod}.{name} = {getattr(m, name)}")
                        getattr(m, name).clear()
        kw = dict(model=args.model, tensor_parallel_size=args.tp or torch.cuda.device_count(), dtype=args.dtype,
                  max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem, enforce_eager=True,
                  limit_mm_per_prompt={"image": 1}, max_num_seqs=16, seed=0)
        t0 = time.time()
        try:  # mask first, then report log-probs (all 5 letters are then in the returned top-k)
            llm = LLM(**kw, logprobs_mode="processed_logprobs")
        except TypeError:
            llm = LLM(**kw)
        print(f"loaded {args.model} in {time.time() - t0:.0f}s  {gpu_stats()}", flush=True)
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, allowed_token_ids=ids)

        kb = None
        if args.kb:
            from kb import KB
            kb = KB(args.kb)

        def request(r):
            ctx = kb.contexts(r.question_bn, list(r.options_bn)) if kb else None
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": build_prompt(r.question_bn, list(r.options_bn), ctx)}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)  # hybrid-thinking models (Qwen3.5+): answer directly
            img = load_image(os.path.join(data_dir, r.image), args.max_pixels)
            return {"prompt": text, "multi_modal_data": {"image": img}}

        t0, failed = time.time(), 0
        for s in range(0, len(todo), args.chunk):
            part = todo.iloc[s:s + args.chunk]
            reqs = [request(r) for r in part.itertuples(index=False)]
            try:
                outs = llm.generate(reqs, sp, use_tqdm=False)
            except Exception as e:  # fall back to one at a time so one bad image costs one question
                print(f"[warn] batch failed ({repr(e)[:200]}); retrying one by one", flush=True)
                outs = []
                for q in reqs:
                    try:
                        outs.append(llm.generate([q], sp, use_tqdm=False)[0])
                    except Exception as e2:
                        print(f"[warn] {repr(e2)[:200]}", flush=True)
                        outs.append(None)
            rows = []
            for r, o in zip(part.itertuples(index=False), outs):
                lp = np.full(5, -math.log(5))
                if o is not None and o.outputs and o.outputs[0].logprobs:
                    d = o.outputs[0].logprobs[0]
                    raw = np.array([d[i].logprob if i in d else -1e4 for i in ids], dtype=float)
                    raw = np.where(np.isfinite(raw), raw, -1e4)
                    lp = raw - np.logaddexp.reduce(raw)
                else:
                    failed += 1
                row = {"id": r.id, "qtype": r.qtype, **{f"lp_{L}": lp[j] for j, L in enumerate(LETTERS)},
                       "pred": LETTERS[int(lp.argmax())]}
                if "answer" in df.columns:
                    row["answer"] = r.answer
                rows.append(row)
            pd.DataFrame(rows).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
            n = s + len(part)
            rate = (time.time() - t0) / n
            print(f"{n}/{len(todo)}  {rate:.2f}s/q  eta {rate * (len(todo) - n) / 60:.1f} min  {gpu_stats()}", flush=True)
        if failed:
            print(f"[warn] {failed} questions failed and got uniform probs")

    res = pd.read_csv(args.out).drop_duplicates("id")
    if "answer" in res.columns:
        res["ok"] = res["pred"] == res["answer"]
        print(f"\nACCURACY {res['ok'].mean():.4f}  (n={len(res)})")
        print(res.groupby("qtype")["ok"].agg(["mean", "count"]).round(3).sort_values("count", ascending=False))
    if args.submission:
        res[["id", "pred"]].rename(columns={"pred": "answer"}).to_csv(args.submission, index=False)


if __name__ == "__main__":
    main()
