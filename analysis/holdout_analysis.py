"""Compare models on a holdout: overall, per question type, and novel-vs-seen
(question text / options never seen in the rest of train), plus stacking.
Usage: python analysis/holdout_analysis.py <data_dir> name1=a.csv name2=b.csv ..."""
import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kaggle"))
from stack import text_scores
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
D = sys.argv[1]; runs = dict(a.split("=", 1) for a in sys.argv[2:])
L5 = "ABCDE"; LP = [f"lp_{c}" for c in L5]
fs = {k: pd.read_csv(v).drop_duplicates("id").set_index("id") for k, v in runs.items()}
ids = sorted(set.intersection(*[set(d.index) for d in fs.values()]))
train = [json.loads(l) for l in open(os.path.join(D, "train.jsonl"), encoding="utf-8")]
byid = {r["id"]: r for r in train}; rest = [r for r in train if r["id"] not in set(ids)]
y = np.array([L5.index(byid[i]["answer"]) for i in ids])
seen_q = {r["question_bn"] for r in rest}; seen_o = {o for r in rest for o in r["options_bn"]}
grp = pd.DataFrame({
    "qtype": fs[next(iter(fs))].loc[ids, "qtype"].values,
    "question": np.where([byid[i]["question_bn"] in seen_q for i in ids], "seen-q", "new-q"),
    "options": np.where([all(o not in seen_o for o in byid[i]["options_bn"]) for i in ids], "all-new-opts", "some-seen-opts"),
}, index=ids)
P = {k: d.loc[ids, LP].values for k, d in fs.items()}
T, _ = text_scores(train, ids, [], [])
P["text"] = T
ok = pd.DataFrame({k: v.argmax(1) == y for k, v in P.items()}, index=ids)
print(f"n={len(ids)}\n== overall ==\n{ok.mean().round(4).to_string()}")
for g in grp:
    print(f"\n== by {g} ==")
    print(ok.groupby(grp[g]).mean().round(3).assign(n=grp[g].value_counts()).sort_values("n", ascending=False).to_string())

def stack_cv(cols, reps=5):
    X = np.stack([P[c] for c in cols], -1); acc = np.zeros(len(ids)); 
    for rep in range(reps):
        for a, b in KFold(5, shuffle=True, random_state=rep).split(X):
            clf = LogisticRegression(max_iter=3000).fit(X[a].reshape(-1, len(cols)), (np.arange(5)[None] == y[a, None]).ravel())
            acc[b] += clf.decision_function(X[b].reshape(-1, len(cols))).reshape(-1, 5).argmax(1) == y[b]
    return pd.Series(acc / reps, index=ids)
print("\n== stacking (5x5 CV on this holdout) ==")
models = [k for k in P if k != "text"]
combos = [[m, "text"] for m in models] + ([models + ["text"]] if len(models) > 1 else []) + ([models] if len(models) > 1 else [])
for c in combos:
    s = stack_cv(c)
    print(f"{'+'.join(c):40s} {s.mean():.4f} | all-new-opts {s[grp.options == 'all-new-opts'].mean():.3f} | some-seen-opts {s[grp.options == 'some-seen-opts'].mean():.3f}")
