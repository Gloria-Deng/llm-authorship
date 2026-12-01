"""Prompt-group recovery for inference (no prompt_id at test time).

Content-word TF-IDF -> cosine -> average-linkage -> cut at a similarity threshold,
with a per-cluster size cap (at most `max_size` answers per prompt).
"""
import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def content_matrix(texts, max_features=60000):
    v = TfidfVectorizer(analyzer='word', ngram_range=(1, 1), min_df=1, sublinear_tf=True,
                        stop_words='english', max_features=max_features, dtype=np.float32)
    X = v.fit_transform(texts)
    return normalize(X, norm='l2', copy=False)


def cluster_texts(texts, thresh=0.55, max_size=18):
    """Return integer cluster ids (0..k-1) with each cluster at most max_size rows."""
    n = len(texts)
    if n == 1:
        return np.zeros(1, dtype=int)
    X = content_matrix(texts)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 1.0)
    D = np.clip(1.0 - S, 0, 2)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method='average')
    labels = fcluster(Z, t=thresh, criterion='distance')
    # split oversized clusters by re-cutting that subset at a higher threshold
    out = np.zeros(n, dtype=int)
    nxt = 0
    for lab in np.unique(labels):
        ids = np.where(labels == lab)[0]
        if len(ids) <= max_size:
            out[ids] = nxt
            nxt += 1
            continue
        sub = squareform(D[np.ix_(ids, ids)], checks=False)
        Zs = linkage(sub, method='average')
        # cut to get ceil(len/max_size) groups
        k = int(np.ceil(len(ids) / max_size))
        sublab = fcluster(Zs, t=k, criterion='maxclust')
        for sl in np.unique(sublab):
            out[ids[sublab == sl]] = nxt
            nxt += 1
    return out
