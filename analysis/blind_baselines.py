"""How far can we get WITHOUT the image? 5-fold CV on train.
Usage: python analysis/blind_baselines.py <data_dir>"""
import json, os, sys, collections, numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
D = sys.argv[1]
tr = [json.loads(l) for l in open(os.path.join(D, "train.jsonl"), encoding="utf-8")]
y = np.array(["ABCDE".index(r["answer"]) for r in tr])
toks = lambda s: set(s.split())
def cgrams(s, n=3): return {s[i:i+n] for i in range(len(s)-n+1)}

def feats(r, ans_cnt, opt_cnt):
    O, q = r["options_bn"], r["question_bn"]
    L = np.array([len(o) for o in O], float)
    F = []
    for i, o in enumerate(O):
        others = [p for j, p in enumerate(O) if j != i]
        n_o, n_a = opt_cnt.get(o, 0), ans_cnt.get(o, 0)
        F.append([
            L[i] / L.max(), float(L[i] == L.max()), float(L[i] == L.min()),          # length
            (n_a + 1) / (n_o + 5), float(n_o > 0),                                     # option prior (smoothed)
            sum(len(toks(o) & toks(p)) for p in others),                              # word overlap w/ other options
            sum(len(cgrams(o) & cgrams(p)) for p in others) / (len(cgrams(o)) + 1),   # char overlap w/ other options
            len(cgrams(o) & cgrams(q)) / (len(cgrams(o)) + 1),                        # overlap w/ question
            float(any(c.isdigit() for c in o)), i == 4,                               # numeric, position E
        ])
    return np.array(F, float)

res = collections.defaultdict(list)
for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(tr)):
    ans_cnt = collections.Counter(tr[i]["options_bn"][y[i]] for i in a)
    opt_cnt = collections.Counter(o for i in a for o in tr[i]["options_bn"])
    Xa = np.vstack([feats(tr[i], ans_cnt, opt_cnt) for i in a]); ya = np.concatenate([[int(j == y[i]) for j in range(5)] for i in a])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xa, ya)
    for i in b:
        s = clf.decision_function(feats(tr[i], ans_cnt, opt_cnt))
        res["logreg (text-only features)"].append(s.argmax() == y[i])
        L = [len(o) for o in tr[i]["options_bn"]]
        res["longest option"].append(int(np.argmax(L)) == y[i])
        res["always A"].append(y[i] == 0)
for k, v in res.items():
    print(f"{k:30s} {np.mean(v)*100:5.1f}%")
print("random guess                    20.0%")
