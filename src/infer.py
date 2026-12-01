"""Inference for name-that-llm: load exported artifacts, score test rows, write submission.

Runs on Kaggle (offline, no internet) or locally for simulation:
  python infer.py --data ../data --artifacts ../artifacts --out submission.csv
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from feats import LABELS, style_features, centre_by_groups  # noqa: E402
import ktransform  # noqa: E402
from grouping import cluster_texts  # noqa: E402


def softmax(L):
    L = L - L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def load_artifacts(adir):
    meta = json.load(open(os.path.join(adir, 'meta.json')))
    views = {}
    for m in meta['members']:
        v = m['view']
        if v and v not in views:
            views[v] = ktransform.load_view(os.path.join(adir, f'view_{v}.npz'))
    members = []
    for m in meta['members']:
        z = np.load(os.path.join(adir, f"m_{m['name']}.npz"), allow_pickle=False)
        rec = dict(m)
        rec['coef'] = z['coef']
        rec['intercept'] = z['intercept']
        if 'mean' in z:
            rec['mean'] = z['mean']
            rec['scale'] = z['scale']
        members.append(rec)
    return meta, views, members


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data')
    ap.add_argument('--artifacts', default='../artifacts')
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--test', default='', help='override test csv path (for simulation)')
    ap.add_argument('--groups', default='', help='optional true groups csv for oracle simulation')
    ap.add_argument('--sinkhorn', type=float, default=0.0)
    args = ap.parse_args()

    meta, views, members = load_artifacts(args.artifacts)
    labels = meta['labels']
    te = pd.read_csv(args.test or os.path.join(args.data, 'test.csv'))
    texts = te['text'].astype(str).tolist()
    print(f'{len(texts)} test rows', flush=True)

    Xv = {k: v.transform(texts) for k, v in views.items()}
    if any(m['view'] is None for m in members):
        st = style_features(texts)

    if args.groups:
        groups = pd.read_csv(args.groups)['prompt_group'].values
    elif len(texts) >= 12:
        c = meta.get('cluster', {})
        groups = cluster_texts(texts, thresh=c.get('thresh', 0.55), max_size=c.get('max_size', 18))
        sizes = pd.Series(groups).value_counts()
        print('clusters', len(sizes), 'median size', int(sizes.median()), flush=True)
    else:
        groups = np.arange(len(texts))

    P = np.zeros((len(texts), len(labels)))
    for m in members:
        if m['view'] is None:
            z = (st - m['mean']) / m['scale']
            logits = z @ m['coef'].T + m['intercept']
            p = softmax(logits)
        else:
            X = Xv[m['view']]
            if m['centred']:
                X = centre_by_groups(X, groups)
            dec = np.asarray(X @ m['coef'].T) + m['intercept']
            p = softmax(dec / max(m['T'], 1e-6))
        P += float(m['w']) * p
        print('member', m['name'], 'w', m['w'], flush=True)

    if args.sinkhorn > 0:
        # soft prior balancing toward uniform class marginals
        logp = np.log(np.clip(P, 1e-12, 1))
        for _ in range(20):
            logp -= args.sinkhorn * (np.log(np.clip(np.exp(logp).mean(0), 1e-12, 1)) - np.log(1.0 / len(labels)))
        P = np.exp(logp)

    pred = [labels[i] for i in P.argmax(1)]
    out = pd.DataFrame({'id': te['id'], 'model': pred})
    out.to_csv(args.out, index=False)
    print(out['model'].value_counts().to_string())
    print('wrote', args.out)


if __name__ == '__main__':
    main()
