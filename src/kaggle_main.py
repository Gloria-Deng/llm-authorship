"""Kaggle inference entry point (self-contained, offline).

Inputs (attached as a Kaggle dataset): meta.json, view_*.npz, m_*.npz,
ktransform.py, grouping.py, feats.py.
"""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

INPUT = '/kaggle/input'
DATA = next((p for p in [f'{INPUT}/competitions/name-that-llm', f'{INPUT}/name-that-llm']
             if os.path.exists(os.path.join(p, 'test.csv'))), None)
if DATA is None:
    cands = glob.glob(f'{INPUT}/**/test.csv', recursive=True)
    DATA = os.path.dirname(cands[0]) if cands else '.'
ART = os.path.dirname(glob.glob(f'{INPUT}/**/meta.json', recursive=True)[0])
sys.path.insert(0, ART)

from feats import LABELS, style_features, centre_by_groups  # noqa: E402
import ktransform  # noqa: E402
from grouping import cluster_texts  # noqa: E402

print('data', DATA)
print('artifacts', ART)


def softmax(L):
    L = L - L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


meta = json.load(open(os.path.join(ART, 'meta.json')))
labels = meta['labels']
te = pd.read_csv(os.path.join(DATA, 'test.csv'))
texts = te['text'].astype(str).tolist()
print(len(texts), 'test rows')

view_names = sorted({m['view'] for m in meta['members'] if m['view']})
views = {v: ktransform.load_view(os.path.join(ART, f'view_{v}.npz')) for v in view_names}
Xv = {k: v.transform(texts) for k, v in views.items()}
print('views transformed')

need_style = any(m['view'] is None for m in meta['members'])
st = style_features(texts) if need_style else None

c = meta.get('cluster', {})
if len(texts) >= 12:
    groups = cluster_texts(texts, thresh=c.get('thresh', 0.55), max_size=c.get('max_size', 18))
    sizes = pd.Series(groups).value_counts()
    print('clusters', len(sizes), 'median', int(sizes.median()), 'max', int(sizes.max()))
else:
    groups = np.arange(len(texts))

P = np.zeros((len(texts), len(labels)))
for m in meta['members']:
    z = np.load(os.path.join(ART, f"m_{m['name']}.npz"), allow_pickle=False)
    coef, inter = z['coef'], z['intercept']
    if m['view'] is None:
        zz = (st - z['mean']) / z['scale']
        p = softmax(zz @ coef.T + inter)
    else:
        X = Xv[m['view']]
        if m['centred']:
            X = centre_by_groups(X, groups)
        p = softmax((np.asarray(X @ coef.T) + inter) / max(m['T'], 1e-6))
    P += float(m['w']) * p
    print('member', m['name'], m['w'])

sub = pd.DataFrame({'id': te['id'], 'model': [labels[i] for i in P.argmax(1)]})
assert len(sub) == len(te) and sub['id'].is_unique and sub['model'].notna().all()
assert set(sub['model']).issubset(set(labels))
sub.to_csv('/kaggle/working/submission.csv', index=False)
print(sub['model'].value_counts().head(20).to_string())
print('wrote /kaggle/working/submission.csv', len(sub))
