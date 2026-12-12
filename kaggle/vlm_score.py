#!/usr/bin/env python3
"""Score the Bangla image MCQ data with an open VLM.

For every question the model sees the image, the question and options A-E, and we
read the next-token logits of the letters A-E (no free-text generation). The five
log-probabilities are saved, so runs can be ensembled later without re-running.

Works on Kaggle (T4 x2, fp16) and on a single RTX 4090 (bf16).

Examples
  # validation on 300 stratified train questions
  python vlm_score.py --model Qwen/Qwen2.5-VL-7B-Instruct --split train --n 300 --out val_q25vl7b.csv
  # blind ablation: same model, no image (how much does the image matter?)
  python vlm_score.py --model Qwen/Qwen2.5-VL-7B-Instruct --split train --n 300 --no-image --out val_q25vl7b_blind.csv
  # full test + submission file
  python vlm_score.py --model Qwen/Qwen2.5-VL-7B-Instruct --split test --out test_q25vl7b.csv --submission submission.csv
"""
import argparse
import glob
import json
import math
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def gpu_stats():
    """'gpu0 97% 11.2/15G 71C | gpu1 ...' from nvidia-smi (all GPUs, a snapshot); '' if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        rows = [[x.strip() for x in l.split(",")] for l in out.strip().splitlines()]
        return " | ".join(f"gpu{i} {u}% {int(m) / 1024:.1f}/{int(t) / 1024:.0f}G {c}C" for i, u, m, t, c in rows)
    except Exception:
        return ""

LETTERS = "ABCDE"
SYSTEM = (
    "আপনি বাংলাদেশের সংস্কৃতি, ভূগোল, ইতিহাস, রাজনীতি ও দৈনন্দিন জীবন সম্পর্কে "
    "অভিজ্ঞ একজন সহকারী। ছবিটি মনোযোগ দিয়ে দেখুন (ছবিতে লেখা থাকলে তা পড়ুন) এবং "
    "বহুনির্বাচনী প্রশ্নের সঠিক উত্তর দিন।"
)
QTYPES = [  # first match wins; same rules as analysis/eda.py
    ("কোন জেলা", "district"), ("কোথায়", "where"), ("কী লেখা", "ocr"), ("কত", "count"),
    ("কোন", "which"), ("কী", "what"), ("কে ", "who"), ("কেন", "why"),
]


def qtype(q):
    return next((v for k, v in QTYPES if k in q), "other")


def find_data_dir(arg):
    if arg:
        return arg
    hits = glob.glob("/kaggle/input/**/train.jsonl", recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    raise SystemExit("--data not given and no train.jsonl under /kaggle/input")


def load_rows(data_dir, split, n, seed, ids_file=None):
    with open(os.path.join(data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(l) for l in f])
    df["qtype"] = df["question_bn"].map(qtype)
    if ids_file:  # score exactly these ids (e.g. a fixed holdout split)
        keep = set(open(ids_file).read().split())
        df = df[df["id"].isin(keep)]
    if n and n < len(df):  # stratified by question type
        frac = n / len(df)
        idx = [i for _, g in df.groupby("qtype")
               for i in g.sample(max(1, round(len(g) * frac)), random_state=seed).index]
        df = df.loc[sorted(idx)]
    return df.reset_index(drop=True)


def load_image(path, max_pixels):
    im = Image.open(path)
    if getattr(im, "n_frames", 1) > 1:
        im.seek(0)  # gif: first frame
    im = im.convert("RGB")  # handles RGBA / P / CMYK / L
    w, h = im.size
    if w * h > max_pixels:
        s = math.sqrt(max_pixels / (w * h))
        w, h = max(28, int(w * s)), max(28, int(h * s))
        im = im.resize((w, h), Image.BICUBIC)
    if min(w, h) < 28:  # vision patch size; tiny images must be upscaled
        s = 28 / min(w, h)
        im = im.resize((math.ceil(w * s), math.ceil(h * s)), Image.BICUBIC)
    return im


def build_prompt(question, options, ctx=None):
    lines = [f"প্রশ্ন: {question}", "", "বিকল্পসমূহ:"]
    lines += [f"{L}. {o}" for L, o in zip(LETTERS, options)]
    if ctx and any(ctx):
        lines += ["", "সহায়ক তথ্য (উইকিপিডিয়া থেকে; প্রাসঙ্গিক না হলে উপেক্ষা করুন):"]
        lines += [f"{L}. {c}" for L, c in zip(LETTERS, ctx) if c]
    lines += ["", "শুধু সঠিক বিকল্পের অক্ষরটি (A, B, C, D অথবা E) লিখুন।"]
    return "\n".join(lines)


def letter_token_ids(tokenizer):
    ids = []
    for L in LETTERS:
        t = tokenizer.encode(L, add_special_tokens=False)
        if len(t) != 1:
            raise SystemExit(f"letter {L!r} is not a single token: {t}")
        ids.append(t[0])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None, help="folder with train.jsonl/test.jsonl/images")
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--n", type=int, default=0, help="stratified subset size (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28, help="resize images above this")
    ap.add_argument("--perms", type=int, default=1, help="cyclic option shifts to average (TTA), 1-5")
    ap.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    ap.add_argument("--no-image", action="store_true", help="blind ablation: question + options only")
    ap.add_argument("--ids-file", default=None, help="only score the ids listed in this file")
    ap.add_argument("--load-4bit", action="store_true",
                    help="bitsandbytes nf4 weights (language model only), for ~27B models on 2x T4")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (peft) to load on top of --model")
    ap.add_argument("--kb", default=None, help="kb_leads.parquet: add Wikipedia snippets for the options (kb.py)")
    ap.add_argument("--template-kwargs", default="{}",
                    help='extra chat-template kwargs as JSON, e.g. \'{"reasoning_strength": "none"}\' (Muse Glimmer)')
    ap.add_argument("--answer-prefix", default="",
                    help="text appended after the generation prompt so the next token is the answer letter, "
                         "e.g. ' to=user<|message|>' for Muse Glimmer (skips its reasoning channel)")
    ap.add_argument("--bnb-compute", choices=["same", "fp16"], default="same",
                    help="with --load-4bit: dtype of the 4-bit matmuls. 'fp16' with --dtype bf16 = fast fp16 tensor-core "
                         "matmuls on T4 while norms/residuals/vision stay bf16 (no overflow there); a question whose "
                         "logits overflow is redone with bf16 matmuls")
    ap.add_argument("--deadline", type=float, default=0,
                    help="unix time: stop cleanly (rows so far are saved; rerun resumes) before a Kaggle session limit")
    ap.add_argument("--out", required=True, help="CSV of per-question log-probs (resumable)")
    ap.add_argument("--submission", default=None, help="write id,answer CSV (test split)")
    args = ap.parse_args()

    data_dir = find_data_dir(args.data)
    df = load_rows(data_dir, args.split, args.n, args.seed, args.ids_file)

    done = set()
    if os.path.exists(args.out):
        done = set(pd.read_csv(args.out)["id"])
        print(f"resuming: {len(done)} rows already in {args.out}")
    todo = df[~df["id"].isin(done)]

    if len(todo):
        # T4 (sm75) reports bf16 as "supported" but only emulates it; use real bf16 only on sm80+
        native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
        dtype = torch.bfloat16 if native_bf16 else torch.float16
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.dtype, dtype)
        print(f"loading {args.model} as {dtype} on {torch.cuda.device_count()} GPU(s)")
        processor = AutoProcessor.from_pretrained(args.model)
        quant = {}
        mm_dtype = torch.float16 if args.bnb_compute == "fp16" else dtype
        if args.load_4bit:
            from transformers import BitsAndBytesConfig
            quant["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=mm_dtype,
                bnb_4bit_use_double_quant=True,  # keep vision + embeddings unquantized (Qwen and Gemma module names)
                llm_int8_skip_modules=["visual", "vision_tower", "embed_vision", "multi_modal_projector",
                                       "embed_tokens", "lm_head"])
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, device_map="auto", attn_implementation="sdpa",
            use_kernels=False, **quant).eval()  # no Hub kernels: they need internet (offline run fails)
        if args.adapter:
            from peft import PeftModel
            if args.load_4bit:  # merging into nf4 weights would re-quantize them: keep LoRA as a separate branch
                model = PeftModel.from_pretrained(model, args.adapter).eval()
                print(f"LoRA adapter {args.adapter} (unmerged, 4-bit base)")
            else:
                model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
                print(f"merged LoRA adapter {args.adapter}")
        ids = letter_token_ids(processor.tokenizer)

        # 4-bit layers whose matmul dtype can be switched per question (bnb casts the input to compute_dtype and
        # the output back to the input dtype, so the rest of the model stays in `dtype`)
        lin4 = []
        if args.load_4bit and mm_dtype != dtype:
            import bitsandbytes as bnb
            lin4 = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
            print(f"{len(lin4)} 4-bit layers: matmuls in {mm_dtype}, rest in {dtype}")
        fb = {"rows": 0, "fallback": 0, "fast": bool(lin4)}

        def set_mm(dt):
            for m in lin4:
                m.compute_dtype = dt

        def forward(inputs):
            with torch.inference_mode():
                try:
                    return model(**inputs, logits_to_keep=1)
                except TypeError:
                    return model(**inputs)

        kb = None
        if args.kb:
            from kb import KB
            kb = KB(args.kb)
            print(f"knowledge base: {args.kb}")

        def letter_logprobs(img, question, options, ctx=None):
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": ([] if img is None else [{"type": "image"}])
                                            + [{"type": "text", "text": build_prompt(question, options, ctx)}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False,  # Qwen3.5+: answer directly; ignored by Qwen3-VL
                                                 **json.loads(args.template_kwargs)) + args.answer_prefix
            kw = {} if img is None else {"images": [img]}
            inputs = processor(text=[text], return_tensors="pt", **kw).to(model.device)
            for k, v in inputs.items():  # pixel_values come as fp32; Gemma-4 does not cast them (Qwen does it itself)
                if torch.is_floating_point(v):
                    inputs[k] = v.to(dtype)
            lg = forward(inputs).logits[0, -1, ids].float()
            if fb["fast"]:
                fb["rows"] += 1
                if not torch.isfinite(lg).all():  # an fp16 matmul overflowed: redo this question with bf16 matmuls
                    fb["fallback"] += 1
                    set_mm(dtype)
                    lg = forward(inputs).logits[0, -1, ids].float()
                    set_mm(mm_dtype)
                    if fb["rows"] >= 20 and fb["fallback"] > fb["rows"] / 2:  # fp16 rarely works: stop paying twice
                        print(f"[warn] {fb['fallback']}/{fb['rows']} questions overflowed in fp16: bf16 matmuls from now on")
                        set_mm(dtype)
                        fb["fast"] = False
            if not torch.isfinite(lg).all():
                raise RuntimeError("non-finite logits (fp16 overflow?)")
            return torch.log_softmax(lg, -1).cpu().numpy()

        buf, t0, nan_rows = [], time.time(), 0
        for i, r in enumerate(todo.itertuples(index=False), 1):
            img = None if args.no_image else load_image(os.path.join(data_dir, r.image), args.max_pixels)
            acc = np.zeros(5)
            ctx = kb.contexts(r.question_bn, list(r.options_bn)) if kb else None
            try:
                for k in range(args.perms):
                    order = [(j + k) % 5 for j in range(5)]  # shown position -> original option
                    lp = letter_logprobs(img, r.question_bn, [r.options_bn[j] for j in order],
                                         [ctx[j] for j in order] if ctx else None)
                    for pos, j in enumerate(order):
                        acc[j] += lp[pos]
                acc /= args.perms
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                nan_rows += 1
                print(f"[warn] {r.id}: {e}; writing uniform probs")
                if nan_rows == 1:
                    import traceback
                    traceback.print_exc()
                if nan_rows == i >= 5:  # a systematic error, not an odd question: stop instead of writing junk
                    raise SystemExit(f"the first {i} questions all failed; stopping")
                acc = np.full(5, -math.log(5))
            row = {"id": r.id, "qtype": r.qtype, **{f"lp_{L}": acc[j] for j, L in enumerate(LETTERS)},
                   "pred": LETTERS[int(acc.argmax())]}
            if "answer" in df.columns:
                row["answer"] = r.answer
            buf.append(row)
            if len(buf) >= 25 or i == len(todo):
                pd.DataFrame(buf).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
                buf = []
                rate = (time.time() - t0) / i
                fbs = f"  fp16-overflow redo {fb['fallback']}/{fb['rows']}" if lin4 else ""
                print(f"{i}/{len(todo)}  {rate:.2f}s/q  eta {rate * (len(todo) - i) / 60:.1f} min  {gpu_stats()}{fbs}",
                      flush=True)
                if args.deadline and time.time() + 3 * rate * 25 > args.deadline:
                    print(f"[warn] stopping at the deadline after {i}/{len(todo)} rows (saved; a rerun resumes)")
                    break
        if nan_rows:
            print(f"[warn] {nan_rows} rows failed and got uniform probs")

    res = pd.read_csv(args.out)
    if "answer" in res.columns:
        res["ok"] = res["pred"] == res["answer"]
        print(f"\nACCURACY {res['ok'].mean():.4f}  (n={len(res)})")
        print(res.groupby("qtype")["ok"].agg(["mean", "count"]).round(3).sort_values("count", ascending=False))
    if args.submission:
        sub = res[["id", "pred"]].rename(columns={"pred": "answer"})
        missing = set(df["id"]) - set(sub["id"])
        if missing:
            print(f"[warn] {len(missing)} ids missing from submission")
        sub.to_csv(args.submission, index=False)
        print(f"wrote {args.submission} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
