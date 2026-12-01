"""Pure numpy/scipy re-implementation of the TF-IDF transforms used in training.

Exports are plain arrays, so the Kaggle inference notebook needs no sklearn and
cannot break on library-version drift. Parity with sklearn is asserted at export
time by export.py (max abs diff < 1e-4).
"""
import re
import numpy as np
import scipy.sparse as sp

_WS = re.compile(r"\s\s+")
TOKEN_RE = re.compile(r"\S+")


def _char_ngrams(text, min_n, max_n):
    text = _WS.sub(" ", text)
    text_len = len(text)
    if min_n == 1:
        ngrams = list(text)
        min_n += 1
    else:
        ngrams = []
    for n in range(min_n, min(max_n + 1, text_len + 1)):
        for i in range(text_len - n + 1):
            ngrams.append(text[i:i + n])
    return ngrams


def _char_wb_ngrams(text, min_n, max_n):
    text = _WS.sub(" ", text)
    ngrams = []
    for w in text.split():
        w = " " + w + " "
        w_len = len(w)
        for n in range(min_n, max_n + 1):
            offset = 0
            ngrams.append(w[offset:offset + n])
            while offset + n < w_len:
                offset += 1
                ngrams.append(w[offset:offset + n])
            if offset == 0:  # count a short word (w_len < n) only once
                break
    return ngrams


def _word_ngrams(text, min_n, max_n, lowercase):
    if lowercase:
        text = text.lower()
    toks = TOKEN_RE.findall(text)
    out = []
    for n in range(min_n, max_n + 1):
        for i in range(len(toks) - n + 1):
            out.append(" ".join(toks[i:i + n]))
    return out


class TfidfView:
    """Holds (analyzer params, vocab, idf, sublinear) and transforms raw texts."""

    def __init__(self, params, vocab, idf):
        self.analyzer = params['analyzer']
        self.min_n, self.max_n = params['ngram_range']
        self.lowercase = params.get('lowercase', True)
        self.sublinear = params.get('sublinear_tf', True)
        self.vocab = vocab                       # dict ngram -> col
        self.idf = np.asarray(idf, dtype=np.float64)

    def _grams(self, text):
        if self.lowercase:
            text = text.lower()
        if self.analyzer == 'char_wb':
            return _char_wb_ngrams(text, self.min_n, self.max_n)
        if self.analyzer == 'char':
            return _char_ngrams(text, self.min_n, self.max_n)
        return _word_ngrams(text, self.min_n, self.max_n, False)

    def transform(self, texts, dtype=np.float32):
        vocab = self.vocab
        ncols = len(self.idf)
        indptr = [0]
        indices = []
        data = []
        for text in texts:
            gf = {}
            for g in self._grams(text):
                j = vocab.get(g)
                if j is not None:
                    gf[j] = gf.get(j, 0) + 1
            if self.sublinear:
                cols = np.fromiter(gf.keys(), dtype=np.int32, count=len(gf))
                vals = np.fromiter((1.0 + np.log(v) for v in gf.values()),
                                   dtype=np.float64, count=len(gf))
            else:
                cols = np.fromiter(gf.keys(), dtype=np.int32, count=len(gf))
                vals = np.fromiter(gf.values(), dtype=np.float64, count=len(gf))
            vals = vals * self.idf[cols]
            norm = np.sqrt((vals * vals).sum())
            if norm > 0:
                vals = vals / norm
            indices.append(cols)
            data.append(vals.astype(dtype))
            indptr.append(indptr[-1] + len(cols))
        if not indices:
            return sp.csr_matrix((0, ncols), dtype=dtype)
        return sp.csr_matrix(
            (np.concatenate(data), np.concatenate(indices), np.asarray(indptr)),
            shape=(len(texts), ncols), dtype=dtype)


def save_view(path_prefix, params, vocab, idf):
    keys = list(vocab.keys())
    np.savez_compressed(
        path_prefix + '.npz',
        analyzer=np.array([params['analyzer']]),
        ngram_min=np.array([params['ngram_range'][0]]),
        ngram_max=np.array([params['ngram_range'][1]]),
        lowercase=np.array([bool(params.get('lowercase', True))]),
        sublinear=np.array([bool(params.get('sublinear_tf', True))]),
        vocab_blob=np.array('\x00'.join(keys)),
        vocab_vals=np.array(list(vocab.values()), dtype=np.int64),
        idf=np.asarray(idf, dtype=np.float64),
        n_vocab=np.array([len(keys)], dtype=np.int64))


def load_view(path):
    z = np.load(path, allow_pickle=False)
    params = dict(analyzer=str(z['analyzer'][0]),
                  ngram_range=(int(z['ngram_min'][0]), int(z['ngram_max'][0])),
                  lowercase=bool(z['lowercase'][0]),
                  sublinear_tf=bool(z['sublinear'][0]))
    keys = str(z['vocab_blob'][()]).split('\x00')
    assert len(keys) == int(z['n_vocab'][0])
    vocab = {k: int(v) for k, v in zip(keys, z['vocab_vals'])}
    return TfidfView(params, vocab, z['idf'])
