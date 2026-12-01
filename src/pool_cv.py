"""CV with the open auxiliary corpus added to training (name-that-llm, CPU-only).

Train rows = train.csv fold rows + a per-model capped sample of the external corpus pool.
Validation = held-out train prompts (grouped by prompt_id); pool never enters val.

Variants: plain / centred (train + pool centred by their own prompt group,
validation centred by its true prompt group = oracle upper bound).
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score, log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import LABELS, L2I, make_views, centre_by_groups  # noqa: E402


def softmax(L):
    L = L - L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_temp(dec, y):
    best = (1.0, 1e9)
    for T in [0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
        ll = log_loss(y, softmax(dec / T), labels=list(range(len(LABELS))))
        if ll < best[1]:
            best = (T, ll)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data')
    ap.add_argument('--pool', default='../data/ntl_open_pool.parquet')
    ap.add_argument('--folds', type=int, default=3)
    ap.add_argument('--cap', type=int, default=5000, help='per-model pool cap')
    ap.add_argument('--views', default='rawchar,word,shape')
    ap.add_argument('--variants', default='plain,centred')
    ap.add_argument('--C', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='runs/pool3.npz')
    args = ap.parse_args()

    t0 = time.time()
    tr = pd.read_csv(os.path.join(args.data, 'train.csv'))
    tr['y'] = tr['model'].map(L2I)
    pool = pd.read_parquet(args.pool)
    pool = pool[~pool['flag_gemini37_routing_risk']].copy()
    pool['y'] = pool['model'].map(L2I)
    pool = pool[pool['y'].notna()]
    rng = np.random.RandomState(args.seed)
    parts = []
    for c, g in pool.groupby('y'):
        if len(g) > args.cap:
            g = g.sample(n=args.cap, random_state=rng)
        parts.append(g)
    pool = pd.concat(parts).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    print('pool kept', len(pool), pool['y'].value_counts().to_dict(), flush=True)

    ntr = len(tr)
    texts = tr['text'].tolist() + pool['text'].tolist()
    y = np.concatenate([tr['y'].values.astype(int), pool['y'].values.astype(int)])
    groups = np.concatenate([tr['prompt_id'].values, ('pool:' + pool['prompt_group'].astype(str)).values])
    is_train = np.zeros(len(texts), bool); is_train[:ntr] = True

    up = np.array(sorted(set(tr['prompt_id'])))
    rng.shuffle(up)
    fold_of_prompt = {p: i % args.folds for i, p in enumerate(up)}

    views = [v.strip() for v in args.views.split(',')]
    variants = [v.strip() for v in args.variants.split(',')]
    # fit vectorizers on the training pool + all train rows (unsupervised, no val rows)
    views_m = make_views(texts, [])
    print('views built', [A.shape for A, _ in views_m], round(time.time()-t0), 's', flush=True)

    scores = {f'{v}|{var}': np.zeros((ntr, len(LABELS))) for v in views for var in variants}
    for f in range(args.folds):
        va_idx = np.where([fold_of_prompt[p] == f for p in tr['prompt_id']])[0]
        tr_mask = np.ones(len(texts), bool)
        tr_mask[va_idx] = False
        tr_mask[:ntr] &= np.array([fold_of_prompt[p] != f for p in tr['prompt_id']])
        te_idx = va_idx
        yva = y[te_idx]
        print(f'fold {f}: train {tr_mask.sum()} val {len(te_idx)}', flush=True)
        for name, (A, _) in zip(views, views_m):
            Xtr, Xva = A[tr_mask], A[te_idx]
            gtr, gva = groups[tr_mask], groups[te_idx]
            ytr = y[tr_mask]
            for var in variants:
                t1 = time.time()
                if var == 'centred':
                    Xa = centre_by_groups(Xtr, gtr)
                    Xb = centre_by_groups(Xva, gva)
                else:
                    Xa, Xb = Xtr, Xva
                clf = LinearSVC(C=args.C, dual=True, max_iter=3000, random_state=args.seed)
                clf.fit(Xa, ytr)
                scores[f'{name}|{var}'][te_idx] = clf.decision_function(Xb)
                print(f'  {name}|{var} fold{f} {round(time.time()-t1)}s', flush=True)

    ytr_all = tr['y'].values.astype(int)
    for key, S in scores.items():
        # only rows scored in this run (all folds)
        mask = np.abs(S).sum(1) > 0
        T = fit_temp(S[mask], ytr_all[mask])
        P = softmax(S / T)
        print(f'{key:18s} bal_acc={balanced_accuracy_score(ytr_all[mask], P[mask].argmax(1)):.4f} T={T}', flush=True)
    np.savez_compressed(args.out, y=ytr_all, S=np.array(list(scores.values())),
                        names=np.array(list(scores.keys())), prompts=tr['prompt_id'].values)
    print('saved', args.out, round(time.time()-t0), 's')


if __name__ == '__main__':
    main()
