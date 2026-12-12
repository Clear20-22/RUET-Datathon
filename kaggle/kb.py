#!/usr/bin/env python3
"""Offline knowledge base from Bangla Wikipedia (CC BY-SA 4.0, wikimedia/wikipedia 20231101.bn).

build:    python kb.py build <bnwiki parquet dir> kb_leads.parquet
          keeps title + the first ~700 chars of every article (the lead), plus a base title
          without the "(...)" disambiguator.
retrieve: KB(path).contexts(question, options) -> 5 short snippets ("" when nothing found)
          For every option we collect candidate articles whose base title is the option text
          (or its parts: text in/out of parentheses, "+ জেলা/উপজেলা"), then pick the candidate whose
          lead overlaps most with the question and the other options, so that e.g. the painter
          "হামিদুর রহমান (চিত্রশিল্পী)" beats the soldier "হামিদুর রহমান" for a question about a monument.
          Options too generic to look up (colours, seasons, numbers, directions) get no snippet.
Retrieval runs inside the Kaggle notebook (CPU), so test-time inference stays in Kaggle and offline.
"""
import collections
import glob
import re
import sys
import unicodedata

import pandas as pd

LEAD_CHARS = 700
SNIPPET_CHARS = 260
GENERIC = set("""লাল নীল সবুজ হলুদ কালো সাদা কমলা বেগুনি গোলাপি খয়েরি বাদামি ধূসর সোনালি রুপালি আকাশি
গ্রীষ্মকাল বর্ষাকাল শরৎকাল হেমন্তকাল শীতকাল বসন্তকাল সকাল দুপুর বিকেল সন্ধ্যা রাত ভোর
ডানে বামে উপরে নিচে মাঝখানে হ্যাঁ না""".split())
PAREN = re.compile(r"\s*\(([^)]*)\)\s*")
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def base_title(t):
    return PAREN.sub(" ", t).strip()


ZW = str.maketrans("", "", "\u200c\u200d\u00ad")  # ZWNJ / ZWJ / soft hyphen


def norm(t):
    """Lookup key: Wikipedia writes র‌্যা with ZWNJ, the dataset with ZWJ, so drop joiners and unify Unicode form."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t).translate(ZW)).strip()


def build(src_dir, out):
    df = pd.concat([pd.read_parquet(f, columns=["title", "text"]) for f in sorted(glob.glob(f"{src_dir}/*.parquet"))])
    df["lead"] = df["text"].str.slice(0, LEAD_CHARS)
    df["base"] = df["title"].map(base_title)
    df[["title", "base", "lead"]].to_parquet(out, index=False)
    print(f"wrote {out}: {len(df)} articles")


def cgrams(s, n=3):
    s = re.sub(r"\s+", " ", s)
    return {s[i:i + n] for i in range(len(s) - n + 1)}


WIKI_FILE = re.compile(r"\[\[(?:চিত্র|File|Image|ফাইল)[^\]]*\]\]")


def clean(text):
    text = WIKI_FILE.sub(" ", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)  # [[a|b]] -> b
    text = re.sub(r"\(\s*[,;]?\s*\)", " ", text)  # empty "()" left by removed templates
    text = re.sub(r"'{2,}", "", text)  # wiki bold/italic quotes
    return re.sub(r"\s+", " ", text).strip()


def first_sentences(text, limit=SNIPPET_CHARS):
    text = clean(text)
    out = ""
    for sent in re.split(r"(?<=[।!?])\s*", text):
        if not sent:
            continue
        if out and len(out) + len(sent) > limit:
            break
        out = (out + " " + sent).strip()
    return out[:limit].rstrip() + ("…" if len(out) > limit else "")


class KB:
    def __init__(self, path):
        df = pd.read_parquet(path)
        self.lead = df["lead"].tolist()
        self.title = df["title"].tolist()
        self.by_base = collections.defaultdict(list)
        for i, b in enumerate(df["base"]):
            self.by_base[norm(b)].append(i)

    def keys(self, opt):
        o = opt.strip()
        if not o or o in GENERIC or re.fullmatch(r"[\d০-৯\s,.%টিজনবছরসালমাসদিন–-]+", o):
            return []
        ks = [o, base_title(o)] + PAREN.findall(o)
        ks += [k + " জেলা" for k in list(ks)] + [k + " উপজেলা" for k in list(ks)]
        return [k for k in dict.fromkeys(ks) if len(k) >= 2]

    def best(self, opt, context):
        cands = {i for k in self.keys(opt) for i in self.by_base.get(norm(k), [])}
        if not cands:
            return None
        cg = cgrams(context)
        main = norm(base_title(opt))  # the option without its "(...)" part is the preferred article name
        score = lambda i: len(cgrams(self.lead[i][:400]) & cg) + (25 if norm(base_title(self.title[i])) == main else 0)
        return max(cands, key=score)

    def contexts(self, question, options):
        out = []
        for j, o in enumerate(options):
            context = question + " " + " ".join(p for k, p in enumerate(options) if k != j)
            i = self.best(o, context)
            out.append("" if i is None else first_sentences(self.lead[i]))
        return out


def coverage(kb_path, data_dir):
    import json
    kb = KB(kb_path)
    for split in ["train", "test"]:
        rows = [json.loads(l) for l in open(f"{data_dir}/{split}.jsonl", encoding="utf-8")]
        n_opt = n_hit = q2 = 0
        for r in rows:
            c = kb.contexts(r["question_bn"], r["options_bn"])
            h = sum(bool(x) for x in c)
            n_opt += 5; n_hit += h; q2 += h >= 2
        print(f"{split}: options with a snippet {n_hit / n_opt:.3f} | questions with >=2 snippets {q2 / len(rows):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "coverage":
        coverage(sys.argv[2], sys.argv[3])
