"""Step A analysis: compare VLMs on the 301-q val set, letter bias, ensembles,
and stacking VLM log-probs with the text-only prior model.
Usage: python analysis/stepA_analysis.py <data_dir> <results_dir>"""
import json, os, sys, glob, collections, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
sys.argv += []  # noqa
D, R = sys.argv[1], sys.argv[2]
L5 = list("ABCDE"); LP = [f"lp_{c}" for c in L5]
fs = {os.path.basename(f)[4:-4]: pd.read_csv(f).sort_values("id").reset_index(drop=True)
      for f in sorted(glob.glob(os.path.join(R, "val_*.csv")))}
base = fs["q3vl8b"]; ids = list(base["id"]); y = base["answer"].map(L5.index).values
for d in fs.values(): assert list(d["id"]) == ids

print("== accuracy by model ==")
for k, d in fs.items(): print(f"{k:16s} {(d.pred == d.answer).mean():.4f}")

print("\n== per question type ==")
t = pd.DataFrame({k: (d.pred == d.answer).values for k, d in fs.items()}); t["qtype"] = base["qtype"]
print(t.groupby("qtype").agg(["mean"]).droplevel(1, axis=1).assign(n=t.groupby("qtype").size()).round(2).sort_values("n", ascending=False))

print("\n== predicted letter distribution (true dist in last row) ==")
dist = {k: d.pred.value_counts(normalize=True).reindex(L5).fillna(0) for k, d in fs.items()}
dist["TRUE"] = base.answer.value_counts(normalize=True).reindex(L5)
print(pd.DataFrame(dist).T.round(3))

print("\n== agreement / oracle ==")
M = ["q3vl8b", "q3vl4b", "q25vl7b"]
ok = {k: (fs[k].pred == fs[k].answer).values for k in M}
print("any-model-correct (oracle):", np.mean(ok[M[0]] | ok[M[1]] | ok[M[2]]).round(4))
for a, b in itertools.combinations(M, 2):
    print(f"{a} vs {b}: same pred {np.mean(fs[a].pred.values == fs[b].pred.values):.3f}")

def acc(S): return np.mean(S.argmax(1) == y)
P = {k: fs[k][LP].values for k in fs}
print("\n== ensembles (avg log-prob) ==")
for combo in [["q3vl8b", "q3vl4b"], ["q3vl8b", "q25vl7b"], M]:
    print("+".join(combo), round(acc(sum(P[k] for k in combo)), 4))
for w in [0.5, 0.6, 0.7]:
    print(f"0.{int(w*10)}*8b + rest", round(acc(w * P["q3vl8b"] + (1 - w) / 2 * (P["q3vl4b"] + P["q25vl7b"])), 4))

# ---- text-only prior model trained on train rows NOT in the val set ----
tr = [json.loads(l) for l in open(os.path.join(D, "train.jsonl"), encoding="utf-8")]
byid = {r["id"]: r for r in tr}; val = set(ids)
toks = lambda s: set(s.split())
def cg(s, n=3): return {s[i:i+n] for i in range(len(s)-n+1)}
def feats(r, ac, oc):
    O, q = r["options_bn"], r["question_bn"]; Ln = np.array([len(o) for o in O], float); F = []
    for i, o in enumerate(O):
        oth = [p for j, p in enumerate(O) if j != i]; no, na = oc.get(o, 0), ac.get(o, 0)
        F.append([Ln[i]/Ln.max(), float(Ln[i] == Ln.max()), float(Ln[i] == Ln.min()), (na+1)/(no+5), float(no > 0),
                  sum(len(toks(o) & toks(p)) for p in oth), sum(len(cg(o) & cg(p)) for p in oth)/(len(cg(o))+1),
                  len(cg(o) & cg(q))/(len(cg(o))+1), float(any(c.isdigit() for c in o)), i == 4])
    return np.array(F, float)
trn = [r for r in tr if r["id"] not in val]
ac = collections.Counter(r["options_bn"]["ABCDE".index(r["answer"])] for r in trn)
oc = collections.Counter(o for r in trn for o in r["options_bn"])
X = np.vstack([feats(r, ac, oc) for r in trn]); Y = np.concatenate([[int(j == "ABCDE".index(r["answer"])) for j in range(5)] for r in trn])
txt = LogisticRegression(max_iter=3000).fit(X, Y)
T = np.array([txt.decision_function(feats(byid[i], ac, oc)) for i in ids])
print("\n== stacking ==")
print("text-only prior on val      ", round(acc(T), 4))

# stack: per-option conditional logit with features [lp_8b, lp_4b, lp_7b, text score]; 5x5 repeated CV on 301 rows
def stack_cv(cols, reps=5):
    accs = []
    F = np.stack([P[c] if c != "text" else T for c in cols], -1)  # (n,5,f)
    for rep in range(reps):
        for a, b in KFold(5, shuffle=True, random_state=rep).split(F):
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(F[a].reshape(-1, len(cols)), (np.arange(5)[None] == y[a, None]).ravel())
            accs.append(np.mean(clf.decision_function(F[b].reshape(-1, len(cols))).reshape(-1, 5).argmax(1) == y[b]))
    return np.mean(accs)
for cols in [["q3vl8b"], ["q3vl8b", "text"], ["q3vl8b", "q3vl4b", "text"], ["q3vl8b", "q3vl4b", "q25vl7b"], ["q3vl8b", "q3vl4b", "q25vl7b", "text"]]:
    print(f"stack {'+'.join(cols):34s} {stack_cv(cols):.4f}")
for w in [0.3, 0.5, 1.0]:
    print(f"fixed: lp_8b + {w}*text            {acc(P['q3vl8b'] + w * T):.4f}")
