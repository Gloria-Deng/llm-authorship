"""Grouped CV harness for name-that-llm (CPU-only).

Protocols
  group   : GroupKFold by prompt_id (all 18 answers of a prompt held out)
  2per    : per fold, 2 random answers per prompt are held out, the other 16 stay in train
            (balanced cross-validation proxy calibrated to the competition metric)

Members (all trained per fold, plain and prompt-centred variants)
  rawchar, word, shape : TF-IDF + LinearSVC
  style_lr             : handcrafted style features + multinomial LogisticRegression
  style_lgbm           : handcrafted style features + LightGBM
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, log_loss
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import LABELS, L2I, make_views, style_features, centre_by_groups, l2norm  # noqa: E402

RNG = np.random.RandomState(0)


def softmax(L):
    L = L - L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_temp(dec, y):
    best = (1.0, 1e9)
    for T in [0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]:
        p = softmax(dec / T)
        ll = log_loss(y, p, labels=list(range(len(LABELS))))
        if ll < best[1]:
            best = (T, ll)
    return best[0]


def member_fit_predict(kind, Xtr, ytr, Xte, gtr=None, gte=None, centre=False, seed=0):
    if centre:
        Xtr = centre_by_groups(Xtr, gtr)
        Xte = centre_by_groups(Xte, gte)
    if kind in ('rawchar', 'word', 'shape'):
        clf = LinearSVC(C=0.5, dual=True, max_iter=3000, random_state=seed)
        clf.fit(Xtr, ytr)
        return clf.decision_function(Xte), clf
    if kind == 'style_lr':
        sc = StandardScaler()
        A = sc.fit_transform(Xtr)
        B = sc.transform(Xte)
        clf = LogisticRegression(C=1.0, max_iter=2000, multi_class='multinomial')
        clf.fit(A, ytr)
        return np.log(np.clip(clf.predict_proba(B), 1e-9, 1)), (sc, clf)
    if kind == 'style_lgbm':
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                                 min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
                                 random_state=seed, n_jobs=4, verbose=-1)
        clf.fit(Xtr, ytr)
        return np.log(np.clip(clf.predict_proba(Xte), 1e-9, 1)), clf
    raise ValueError(kind)


def blend_search(P, y, iters=4000, seed=0):
    """Random simplex search maximising balanced accuracy (with log-loss as tiebreak)."""
    rng = np.random.RandomState(seed)
    m = P.shape[0]
    best_w = np.ones(m) / m
    best = balanced_accuracy_score(y, np.argmax(np.tensordot(best_w, P, axes=1), axis=1))
    for _ in range(iters):
        w = rng.dirichlet(np.ones(m) * 0.7)
        pred = np.argmax(np.tensordot(w, P, axes=1), axis=1)
        s = balanced_accuracy_score(y, pred)
        if s > best + 1e-9:
            best, best_w = s, w
    return best_w, best


def subsample_2per(prompt, y, pred, reps=30, seed=0):
    rng = np.random.RandomState(seed)
    by = {}
    for i, p in enumerate(prompt):
        by.setdefault(p, []).append(i)
    scores = []
    for _ in range(reps):
        idx = []
        for p, ids in by.items():
            k = min(2, len(ids))
            idx.extend(rng.choice(ids, size=k, replace=False).tolist())
        idx = np.array(idx)
        scores.append(balanced_accuracy_score(y[idx], pred[idx]))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--protocol', default='group', choices=['group', '2per'])
    ap.add_argument('--out', default='oof_group.npz')
    ap.add_argument('--members', default='rawchar,word,shape,style_lr,style_lgbm')
    ap.add_argument('--variants', default='plain,centred')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    tr = pd.read_csv(os.path.join(args.data, 'train.csv'))
    tr['y'] = tr['model'].map(L2I)
    assert tr['y'].notna().all()
    texts = tr['text'].tolist()
    y = tr['y'].values.astype(int)
    prompts = tr['prompt_id'].values
    up = np.array(sorted(set(prompts)))
    rng = np.random.RandomState(args.seed)
    rng.shuffle(up)
    fold_of_prompt = {p: i % args.folds for i, p in enumerate(up)}

    members = [m.strip() for m in args.members.split(',') if m.strip()]
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    kinds = sorted(set(members))
    style = style_features(texts)
    print('style features', style.shape, flush=True)

    # OOF score storage per member
    oof = {}
    for m in kinds:
        for v in variants:
            if m.startswith('style') and v == 'centred':
                continue
            oof[f'{m}|{v}'] = np.zeros((len(tr), len(LABELS)))

    t2 = time.time()
    for f in range(args.folds):
        if args.protocol == 'group':
            va = np.where([fold_of_prompt[p] == f for p in prompts])[0]
            trn = np.where([fold_of_prompt[p] != f for p in prompts])[0]
        else:
            trn, va = [], []
            for p in up:
                ids = np.where(prompts == p)[0]
                pick = rng.choice(ids, size=min(2, len(ids)), replace=False)
                va.extend(pick.tolist())
                trn.extend([i for i in ids if i not in set(pick.tolist())])
            trn, va = np.array(trn), np.array(va)
        print(f'fold {f}: train {len(trn)} val {len(va)}', flush=True)

        tr_texts = [texts[i] for i in trn]
        va_texts = [texts[i] for i in va]
        views = make_views(tr_texts, [va_texts])
        view_te = {}
        for name, (A, Bs) in zip(['rawchar', 'word', 'shape'], views):
            view_te[name] = (A, Bs[0])
        view_te['style'] = (style[trn], style[va])

        for m in kinds:
            Xtr_m, Xte_m = view_te['style' if m.startswith('style') else m]
            for v in variants:
                if m.startswith('style') and v == 'centred':
                    continue
                dec, _ = member_fit_predict(
                    m, Xtr_m, y[trn], Xte_m,
                    gtr=prompts[trn], gte=prompts[va],
                    centre=(v == 'centred'), seed=args.seed)
                key = f'{m}|{v}'
                if m.startswith('style'):
                    oof[key][va] = dec  # already log-prob
                else:
                    oof[key][va] = dec  # decision scores (blend via softmax+T)
            print(f'  {m} done {round(time.time()-t2)}s', flush=True)

    # temperature-scale and evaluate each member
    results = {}
    P_list, names = [], []
    for key, S in oof.items():
        m = key.split('|')[0]
        if m.startswith('style'):
            P = np.exp(S)
            P = P / P.sum(1, keepdims=True)
            results[key] = {'bal_acc': balanced_accuracy_score(y, P.argmax(1))}
        else:
            T = fit_temp(S, y)
            P = softmax(S / T)
            results[key] = {'bal_acc': balanced_accuracy_score(y, P.argmax(1)), 'T': T}
        P_list.append(P)
        names.append(key)
    print('\n=== members (OOF, protocol=%s) ===' % args.protocol)
    for k in sorted(results, key=lambda k: -results[k]['bal_acc']):
        print(f"  {k:22s} bal_acc={results[k]['bal_acc']:.4f}")

    w, best = blend_search(np.array(P_list), y)
    print('\nblend weights:')
    for n, wi in zip(names, w):
        if wi > 0.01:
            print(f'  {n:22s} {wi:.3f}')
    print(f'BLEND OOF bal_acc = {best:.4f}')
    pred = np.argmax(np.tensordot(w, np.array(P_list), axes=1), axis=1)
    m2, s2 = subsample_2per(prompts, y, pred)
    print(f'BLEND 2-per-prompt bal_acc = {m2:.4f} +- {s2:.4f}')
    print(f'total {round(time.time()-t0)}s')

    np.savez_compressed(args.out, y=y, prompts=prompts, names=np.array(names),
                        P=np.array(P_list), w=w, protocols=args.protocol)
    print('saved', args.out)


if __name__ == '__main__':
    main()
