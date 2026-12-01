"""Train final members on train.csv (+ external corpus pool) and export dependency-free artifacts.

The Kaggle inference notebook only needs numpy/scipy/pandas plus ktransform.py,
so nothing here can break on a sklearn/transformers version change.

Usage:
  python export.py --data ../data --pool ../data/ntl_open_pool.parquet \
      --cap 3000 --config configs/v1.json --out ../artifacts
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import LABELS, L2I, style_features, centre_by_groups  # noqa: E402
import ktransform  # noqa: E402


def build_view(kind, train_texts):
    if kind == 'rawchar':
        params = dict(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                      max_features=300000, lowercase=True)
        texts = train_texts
    elif kind == 'word':
        params = dict(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 2), min_df=2,
                      sublinear_tf=True, max_features=200000, lowercase=False)
        texts = train_texts
    elif kind == 'shape':
        from feats import shapegram
        params = dict(analyzer='char', ngram_range=(1, 4), min_df=2, sublinear_tf=True,
                      max_features=200000, lowercase=True)
        texts = [shapegram(t) for t in train_texts]
    else:
        raise ValueError(kind)
    v = TfidfVectorizer(dtype=np.float32, **params)
    X = v.fit_transform(texts)
    return v, params, X


def export_view(v, params, prefix):
    ktransform.save_view(prefix, params, v.vocabulary_, v.idf_)
    return ktransform.load_view(prefix + '.npz')


def verify_parity(sk_view, our_view, texts, n=32, tag=''):
    A = sk_view.transform(texts[:n])
    B = our_view.transform(texts[:n])
    d = abs(A - B).max()
    print(f'[parity] {tag}: max|sklearn-ourtfidf| = {d:.2e}')
    if d > 1e-4:
        raise SystemExit(f'parity check failed for {tag}: {d}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data')
    ap.add_argument('--pool', default='../data/ntl_open_pool.parquet')
    ap.add_argument('--cap', type=int, default=3000)
    ap.add_argument('--config', default='')
    ap.add_argument('--out', default='../artifacts')
    ap.add_argument('--C', type=float, default=0.5)
    ap.add_argument('--no-pool', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    if args.config and os.path.exists(args.config):
        cfg = json.load(open(args.config))
    else:
        cfg = {'members': [
            {'name': 'rawchar_plain', 'view': 'rawchar', 'centred': False, 'w': 1.0, 'T': 1.0},
            {'name': 'word_plain', 'view': 'word', 'centred': False, 'w': 1.0, 'T': 1.0},
            {'name': 'shape_plain', 'view': 'shape', 'centred': False, 'w': 1.0, 'T': 1.0},
            {'name': 'style_lr', 'view': None, 'centred': False, 'w': 1.0, 'T': 1.0},
        ], 'cluster': {'thresh': 0.55, 'max_size': 18}}

    tr = pd.read_csv(os.path.join(args.data, 'train.csv'))
    tr['y'] = tr['model'].map(L2I)
    texts = tr['text'].tolist()
    y = tr['y'].values.astype(int)
    groups = tr['prompt_id'].values
    if not args.no_pool and os.path.exists(args.pool):
        pool = pd.read_parquet(args.pool)
        pool = pool[~pool['flag_gemini37_routing_risk']].copy()
        pool['y'] = pool['model'].map(L2I)
        pool = pool[pool['y'].notna()]
        rng = np.random.RandomState(0)
        parts = []
        for c, g in pool.groupby('y'):
            if len(g) > args.cap:
                g = g.sample(n=args.cap, random_state=rng)
            parts.append(g)
        pool = pd.concat(parts).sample(frac=1.0, random_state=rng).reset_index(drop=True)
        texts = texts + pool['text'].tolist()
        y = np.concatenate([y, pool['y'].values.astype(int)])
        groups = np.concatenate([groups, ('pool:' + pool['prompt_group'].astype(str)).values])
    print(f'rows train+pool = {len(texts)}', flush=True)

    views = sorted({m['view'] for m in cfg['members'] if m['view']})
    mats = {}
    for kind in views:
        v, params, X = build_view(kind, texts)
        our = export_view(v, params, os.path.join(args.out, 'view_' + kind))
        verify_parity(v, our, texts, tag=kind)
        mats[kind] = X
        print(f'{kind}: {X.shape} vocab={len(v.vocabulary_)}', flush=True)

    style = None
    if any(m['view'] is None for m in cfg['members']):
        style = style_features(texts)
        print('style', style.shape, flush=True)

    meta = {'labels': LABELS, 'members': [], 'cluster': cfg.get('cluster', {})}
    for m in cfg['members']:
        name, kind = m['name'], m['view']
        if kind is None:
            sc = StandardScaler()
            A = sc.fit_transform(style)
            clf = LogisticRegression(C=m.get('C', 1.0), max_iter=2000)
            clf.fit(A, y)
            np.savez(os.path.join(args.out, f'm_{name}.npz'),
                     coef=clf.coef_.astype(np.float32), intercept=clf.intercept_.astype(np.float32),
                     mean=sc.mean_.astype(np.float64), scale=sc.scale_.astype(np.float64),
                     kind=np.array(['style_lr']))
        else:
            X = mats[kind]
            if m['centred']:
                X = centre_by_groups(X, groups)
            clf = LinearSVC(C=m.get('C', args.C), dual=True, max_iter=3000, random_state=0)
            clf.fit(X, y)
            np.savez(os.path.join(args.out, f'm_{name}.npz'),
                     coef=clf.coef_.astype(np.float32), intercept=clf.intercept_.astype(np.float32),
                     kind=np.array(['svc']))
        meta['members'].append({k: m[k] for k in ('name', 'view', 'centred', 'w', 'T')})
        print('fitted', name, flush=True)

    json.dump(meta, open(os.path.join(args.out, 'meta.json'), 'w'), indent=1)
    print('wrote', args.out, round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
