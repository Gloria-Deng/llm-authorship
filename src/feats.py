"""Feature builders for name-that-llm (CPU-only, sklearn).

Views
  rawchar : char_wb TF-IDF on the raw text
  word    : word TF-IDF with punctuation kept (token = non-space run)
  shape   : char TF-IDF on a shapegram (letters/digits masked, punctuation kept)
  style   : handcrafted numeric style features
"""
import re
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

LABELS = sorted([
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra',
    'gpt-6-astra', 'kimi-k3', 'qwen3.8-max',
])
L2I = {l: i for i, l in enumerate(LABELS)}

SHAPE_MAP = {}
for _c in 'abcdefghijklmnopqrstuvwxyz':
    SHAPE_MAP[ord(_c)] = 'a'
for _c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
    SHAPE_MAP[ord(_c)] = 'A'
for _c in '0123456789':
    SHAPE_MAP[ord(_c)] = '0'


def shapegram(text):
    """Letters -> a/A, digits -> 0, everything else (incl. punctuation/space) kept."""
    out = []
    for ch in text:
        o = ord(ch)
        if o < 128:
            out.append(SHAPE_MAP.get(o, ch))
        elif ch in '\u2018\u2019\u201c\u201d\u2013\u2014\u2026\u00a0':
            out.append(ch)
        elif o > 0x1F000:
            out.append('\u2605')  # emoji
        else:
            out.append('U')
    return ''.join(out)


EMOJI_RE = re.compile('[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]')
SENT_RE = re.compile(r'[.!?]+(?:\s|$)')


def style_features(texts):
    """Dense handcrafted style matrix (n, d)."""
    rows = []
    for t in texts:
        n = len(t)
        s = t + ' '
        words = t.split()
        nw = max(len(words), 1)
        uni = len(set(w.lower() for w in words))
        sents = max(len(SENT_RE.findall(t)), 1)
        paras = t.split('\n\n')
        lines = t.split('\n')
        wl = [len(w) for w in words] or [0]
        low = t.lower()
        n_upper = sum(1 for c in t if c.isupper())
        n_digit = sum(1 for c in t if c.isdigit())
        n_alpha = sum(1 for c in t if c.isalpha())
        n_nonascii = sum(1 for c in t if ord(c) > 127)
        n_emoji = len(EMOJI_RE.findall(t))
        n_curly_apos = t.count('\u2019')
        n_curly_quote = t.count('\u201c') + t.count('\u201d')
        n_straight_quote = t.count('"')
        n_emdash = t.count('\u2014')
        n_endash = t.count('\u2013')
        n_hyph_dash = len(re.findall(r' - ', t))
        n_dashdash = t.count('--')
        n_ellipsis = t.count('...') + t.count('\u2026')
        n_semi = t.count(';')
        n_colon = t.count(':')
        n_comma = t.count(',')
        n_bang = t.count('!')
        n_q = t.count('?')
        n_paren = t.count('(') + t.count(')')
        n_brack = t.count('[') + t.count(']')
        n_bullet = len(re.findall(r'(?m)^\s*[-*\u2022]\s', t))
        n_numlist = len(re.findall(r'(?m)^\s*\d+[.)]\s', t))
        n_md_bold = t.count('**')
        n_md_hash = len(re.findall(r'(?m)^#{1,6}\s', t))
        n_backtick = t.count('`')
        n_pipe = t.count('|')
        n_nl = t.count('\n')
        n_nl2 = t.count('\n\n')
        n_lead_space = sum(1 for ln in lines if ln[:1] == ' ')
        n_trail_space = len(re.findall(r'[ \t]+\n', t))
        n_double_space = t.count('  ')
        n_nbsp = t.count('\u00a0')
        n_tab = t.count('\t')
        n_thin = t.count('\u2009') + t.count('\u202f')
        n_zw = t.count('\u200b') + t.count('\ufeff')
        first_word_cap = int(bool(re.match(r'^[A-Z]', t)))
        ends_period = int(t.rstrip()[-1:] in '.!?"\u201d')
        oxford = len(re.findall(r',\s+(?:and|or)\s', t))
        hedges = sum(low.count(w) for w in ('however', 'therefore', 'moreover', 'furthermore',
                                            'nevertheless', 'indeed', 'arguably', 'perhaps',
                                            'certainly', 'ultimately', 'crucially', 'notably'))
        firstperson = sum(low.count(w) for w in (' i ', "i'm", 'i think', 'i believe', 'my '))
        boiler = sum(low.count(w) for w in ('sure', 'certainly', 'here is', "here's", 'as an ai',
                                            'great question', 'absolutely', 'of course'))
        tok_ratio = uni / nw
        hapax = len([w for w in set(words) if words.count(w) == 1]) / nw
        comma_per_sent = n_comma / sents
        chars_per_para = n / max(len(paras), 1)
        line_lens = [len(ln) for ln in lines] or [0]
        ent = 0.0
        if n:
            from collections import Counter
            cnt = Counter(t)
            ent = -sum((v / n) * np.log(v / n) for v in cnt.values())
        feats = [
            np.log1p(n), np.log1p(nw), np.log1p(uni), np.log1p(sents), np.log1p(len(paras)),
            nw / sents, np.mean(wl), np.std(wl), max(wl), n_upper / max(n_alpha, 1),
            n_digit / max(n, 1), n_nonascii / max(n, 1), np.log1p(n_emoji),
            n_curly_apos / max(nw, 1), n_curly_quote / max(nw, 1), n_straight_quote / max(nw, 1),
            n_emdash / max(nw, 1), n_endash / max(nw, 1), n_hyph_dash / max(nw, 1),
            n_dashdash / max(nw, 1), n_ellipsis / max(nw, 1), n_semi / max(nw, 1),
            n_colon / max(nw, 1), n_comma / max(nw, 1), n_bang / max(nw, 1), n_q / max(nw, 1),
            n_paren / max(nw, 1), n_brack / max(nw, 1), n_bullet, n_numlist, n_md_bold,
            n_md_hash, n_backtick / max(nw, 1), n_pipe, n_nl / max(nw, 1), n_nl2,
            n_lead_space / max(len(lines), 1), n_trail_space / max(len(lines), 1),
            n_double_space / max(nw, 1), n_nbsp, n_tab, n_thin, n_zw,
            first_word_cap, ends_period, oxford / max(nw, 1), hedges / max(nw, 1),
            firstperson / max(nw, 1), boiler, tok_ratio, hapax, comma_per_sent,
            np.log1p(chars_per_para), np.mean(line_lens), np.std(line_lens), ent,
            n_upper / max(nw, 1), n_alpha / max(n, 1),
        ]
        rows.append(feats)
    X = np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X


def make_views(train_texts, other_texts_list):
    """Fit all text views on train_texts, return list of (Xtr, [Xother...])."""
    out = []

    def add(vec, tr, ots):
        A = vec.fit_transform(tr)
        Bs = [vec.transform(o) for o in ots]
        out.append((A, Bs))

    v = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                        max_features=300000, dtype=np.float32)
    add(v, train_texts, other_texts_list)

    v = TfidfVectorizer(analyzer='word', token_pattern=r'\S+', ngram_range=(1, 2), min_df=2,
                        sublinear_tf=True, max_features=200000, lowercase=False, dtype=np.float32)
    add(v, train_texts, other_texts_list)

    tr_shape = [shapegram(t) for t in train_texts]
    ot_shape = [[shapegram(t) for t in o] for o in other_texts_list]
    v = TfidfVectorizer(analyzer='char', ngram_range=(1, 4), min_df=2, sublinear_tf=True,
                        max_features=200000, dtype=np.float32)
    A = v.fit_transform(tr_shape)
    out.append((A, [v.transform(o) for o in ot_shape]))
    return out


def l2norm(X):
    if sp.issparse(X):
        from sklearn.preprocessing import normalize
        return normalize(X, norm='l2', copy=True)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def centre_by_groups(X, groups):
    """Subtract the group mean of L2-normalised rows; rows in size-1 groups unchanged."""
    Xn = l2norm(X)
    groups = np.asarray(groups)
    out = Xn.copy()
    uniq, inv = np.unique(groups, return_inverse=True)
    if sp.issparse(Xn):
        M = sp.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(uniq), len(inv)))
        cnt = np.asarray(M.sum(axis=1)).ravel()
        means = np.asarray((M @ Xn).todense()) / np.maximum(cnt, 1)[:, None]
        keep = cnt[inv] > 1
        out = Xn - sp.csr_matrix(means)[inv].multiply(keep.astype(np.float32)[:, None])
        out = out.tocsr()
    else:
        means = np.zeros((len(uniq), Xn.shape[1]))
        np.add.at(means, inv, Xn)
        cnt = np.bincount(inv, minlength=len(uniq))
        means /= np.maximum(cnt, 1)[:, None]
        keep = cnt[inv] > 1
        out = Xn - means[inv] * keep[:, None]
    return out
