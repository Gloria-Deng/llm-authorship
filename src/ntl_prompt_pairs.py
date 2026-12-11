"""Learn which passages answer the same prompt and resolve close label collisions."""

from collections import Counter
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


WORD = re.compile(r"[a-z][a-z'-]{2,}")


def content_words(text):
    return [word for word in WORD.findall(text.lower()) if word not in ENGLISH_STOP_WORDS]


class PromptPairs:
    def __init__(self, texts):
        tokens = [content_words(text) for text in texts]
        cleaned = [' '.join(words) for words in tokens]
        self.words = [set(words) for words in tokens]
        self.freq = Counter(word for words in self.words for word in words)
        self.matrices = []
        for analyzer, ngrams in [('word', (1, 1)), ('word', (2, 3)), ('char', (3, 5))]:
            vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, sublinear_tf=True,
                                         dtype=np.float32, min_df=2 if len(texts) > 12 else 1)
            features = vectorizer.fit_transform(cleaned)
            self.matrices.append((features @ features.T).toarray())
        self.similarity = (.60 * self.matrices[0] + .15 * self.matrices[1] + .25 * self.matrices[2])
        np.fill_diagonal(self.similarity, 0)

    def neighbors(self, rows, count=12):
        similarity = self.similarity[np.ix_(rows, rows)]
        count = min(count, len(rows) - 1)
        indices = np.argpartition(-similarity, count, axis=1)[:, :count]
        a = np.repeat(rows, count)
        b = rows[indices.ravel()]
        keep = (a != b) & (self.similarity[a, b] > 0)
        pairs = np.unique(np.sort(np.column_stack([a[keep], b[keep]]), axis=1), axis=0)
        return pairs[:, 0], pairs[:, 1]

    def features(self, a, b):
        overlap = []
        for i, j in zip(a, b):
            common = self.words[i] & self.words[j]
            threshold = max(3, len(self.words) // 40)
            rare = sum(self.freq[word] <= threshold for word in common)
            overlap.append((len(common), rare, len(common) / max(1, min(len(self.words[i]), len(self.words[j])))))
        return np.column_stack([*(m[a, b] for m in self.matrices), np.asarray(overlap).reshape(-1, 3)])

    def fit(self, groups, rows):
        a, b = self.neighbors(rows, count=20)
        self.model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=35,
                                                     learning_rate=.08, l2_regularization=2, random_state=7)
        self.model.fit(self.features(a, b), groups[a] == groups[b])
        return self

    def probabilities(self, a, b):
        return self.model.predict_proba(self.features(a, b))[:, 1]


def pair_choices(probs, current, families, a, b, same_prompt, *, threshold=.80,
                 strength=.80, sibling_only=True):
    """Approximate label marginals under uncertain within-prompt uniqueness."""
    result = current.copy()
    best = probs.argmax(axis=1)
    used = np.zeros(len(current), dtype=bool)
    for k in np.argsort(-same_prompt, kind='stable'):
        i, j = a[k], b[k]
        if same_prompt[k] < threshold:
            break
        if used[i] or used[j] or current[i] != best[i] or current[j] != best[j]:
            continue
        used[i] = used[j] = True
        if current[i] != current[j]:
            continue
        label = current[i]
        if families[label] == 'glm':
            continue
        weight = same_prompt[k] * strength
        updated_i = probs[i] * (1 - weight * probs[j])
        updated_j = probs[j] * (1 - weight * probs[i])
        new_i, new_j = updated_i.argmax(), updated_j.argmax()
        if new_i != label and new_j != label:
            if updated_i[new_i] - updated_i[label] > updated_j[new_j] - updated_j[label]:
                new_j = label
            else:
                new_i = label
        if not sibling_only or families[new_i] == families[label]:
            result[i] = new_i
        if not sibling_only or families[new_j] == families[label]:
            result[j] = new_j
    return result


def refine_with_prompt_pairs(train_texts, train_groups, query_texts, probs, labels, current, **settings):
    train = PromptPairs(train_texts).fit(np.asarray(train_groups), np.arange(len(train_texts)))
    query = PromptPairs(query_texts)
    a, b = query.neighbors(np.arange(len(query_texts)))
    encoded = np.asarray([labels.index(value) for value in current])
    families = np.asarray([label.split('-')[0] for label in labels])
    same_prompt = train.model.predict_proba(query.features(a, b))[:, 1]
    adjusted = pair_choices(probs, encoded, families, a, b, same_prompt, **settings)
    return np.asarray(labels)[adjusted]
