#!/usr/bin/env python3
"""Stack VLM letter log-probs with a text-only prior and write the submission.

Per-option features: lp of each VLM + score of a text-only logistic regression
(option length, how often the option text was correct in train, overlaps, ...).
A conditional-logit stacker (logistic regression over the 5 options) is fit on train
questions the VLMs were run on, then applied to test.

Leakage control: the text score for a train question comes from a text model fit on
the OTHER folds (5-fold out-of-fold over all of train); test uses a model fit on all train.

  python stack.py --data DIR --train-csvs tr_8b.csv,tr_4b.csv --test-csvs te_8b.csv,te_4b.csv --out submission.csv
"""
import argparse, collections, json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

L5 = "ABCDE"
LP = [f"lp_{c}" for c in L5]


def toks(s): return set(s.split())
def cg(s, n=3): return {s[i:i + n] for i in range(len(s) - n + 1)}


def text_feats(r, ans_cnt, opt_cnt):
    O, q = r["options_bn"], r["question_bn"]
    Ln = np.array([len(o) for o in O], float)
    F = []
    for i, o in enumerate(O):
        oth = [p for j, p in enumerate(O) if j != i]
        no, na = opt_cnt.get(o, 0), ans_cnt.get(o, 0)
        F.append([Ln[i] / Ln.max(), float(Ln[i] == Ln.max()), float(Ln[i] == Ln.min()),
                  (na + 1) / (no + 5), float(no > 0),
                  sum(len(toks(o) & toks(p)) for p in oth),
                  sum(len(cg(o) & cg(p)) for p in oth) / (len(cg(o)) + 1),
                  len(cg(o) & cg(q)) / (len(cg(o)) + 1),
                  float(any(c.isdigit() for c in o)), float(i == 4)])
    return np.array(F, float)


def fit_text(rows):
    ac = collections.Counter(r["options_bn"][L5.index(r["answer"])] for r in rows)
    oc = collections.Counter(o for r in rows for o in r["options_bn"])
    X = np.vstack([text_feats(r, ac, oc) for r in rows])
    Y = np.concatenate([[int(j == L5.index(r["answer"])) for j in range(5)] for r in rows])
    clf = LogisticRegression(max_iter=3000).fit(X, Y)
    return lambda r: clf.decision_function(text_feats(r, ac, oc))


def text_scores(train, ids_train, test, ids_test, folds=5, seed=0):
    byid = {r["id"]: r for r in train}
    oof = {}
    for a, b in KFold(folds, shuffle=True, random_state=seed).split(train):
        f = fit_text([train[i] for i in a])
        for i in b:
            oof[train[i]["id"]] = f(train[i])
    T_tr = np.array([oof[i] for i in ids_train])
    f_all = fit_text(train)
    tbyid = {r["id"]: r for r in test}
    T_te = np.array([f_all(tbyid[i]) for i in ids_test]) if ids_test else np.zeros((0, 5))
    return T_tr, T_te


def load_lp(paths, ids):
    out = []
    for p in paths:
        d = pd.read_csv(p).drop_duplicates("id").set_index("id")
        missing = set(ids) - set(d.index)
        if missing:
            raise SystemExit(f"{p}: {len(missing)} ids missing")
        out.append(d.loc[ids, LP].values)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-csvs", required=True, help="comma list, VLM log-probs on train questions")
    ap.add_argument("--test-csvs", default="", help="comma list, same models in the same order, on test")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()

    rd = lambda s: [json.loads(l) for l in open(os.path.join(a.data, f"{s}.jsonl"), encoding="utf-8")]
    train = rd("train")
    trp = a.train_csvs.split(",")
    tep = [p for p in a.test_csvs.split(",") if p]
    ids_tr = sorted(set.intersection(*[set(pd.read_csv(p)["id"]) for p in trp]))
    y = np.array([L5.index({r["id"]: r["answer"] for r in train}[i]) for i in ids_tr])
    test = rd("test") if tep else []
    ids_te = [r["id"] for r in test]

    F_tr, F_te = load_lp(trp, ids_tr), (load_lp(tep, ids_te) if tep else [])
    names = [os.path.basename(p) for p in trp]
    if not a.no_text:
        T_tr, T_te = text_scores(train, ids_tr, test, ids_te)
        F_tr.append(T_tr); F_te.append(T_te) if tep else None
        names.append("text")
    Xtr = np.stack(F_tr, -1)  # (n, 5, f)
    onehot = (np.arange(5)[None] == y[:, None]).ravel()
    fit = lambda X, idx: LogisticRegression(max_iter=3000, C=a.C).fit(X[idx].reshape(-1, X.shape[-1]), onehot.reshape(-1, 5)[idx].ravel())
    score = lambda clf, X: clf.decision_function(X.reshape(-1, X.shape[-1])).reshape(-1, 5)

    print(f"stacker rows: {len(ids_tr)}  features: {names}")
    for k, n in enumerate(names):
        print(f"  {n:28s} alone acc {np.mean(Xtr[:, :, k].argmax(1) == y):.4f}")
    accs = []
    for rep in range(5):
        for tr_i, va_i in KFold(5, shuffle=True, random_state=rep).split(Xtr):
            accs.append(np.mean(score(fit(Xtr, tr_i), Xtr[va_i]).argmax(1) == y[va_i]))
    print(f"STACK CV ACC {np.mean(accs):.4f} (+-{np.std(accs) / np.sqrt(len(accs)):.4f})")

    clf = fit(Xtr, np.arange(len(ids_tr)))
    print("weights:", dict(zip(names, clf.coef_[0].round(3))), "bias", clf.intercept_.round(3))
    if tep:
        S = score(clf, np.stack(F_te, -1))
        sub = pd.DataFrame({"id": ids_te, "answer": [L5[i] for i in S.argmax(1)]})
        sub.to_csv(a.out, index=False)
        print(f"wrote {a.out} ({len(sub)} rows); letter dist:", sub.answer.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
