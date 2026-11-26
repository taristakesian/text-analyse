"""Классификация, поиск и тематическое моделирование для Ubuntu Dialogue Corpus."""

import argparse
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

LAB1 = Path(__file__).resolve().parent.parent / 'lab1'
LONG_DIALOGUE = 21
SEED = 42
LABELS = [0, 1]
WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")


def tokenize(text):
    return WORD.findall(text.casefold())


def load_dialogues():
    messages = pd.read_csv(LAB1 / 'data/sample.csv.gz', dtype=str, keep_default_na=False)
    split = pd.read_csv(LAB1 / 'results/split_manifest.csv').set_index('group_id', verify_integrity=True)
    messages = messages[messages.text.str.strip().ne('')].copy()
    messages['date'] = pd.to_datetime(messages.date, utc=True)
    assert messages.date.notna().all()
    # Для одинаковых временных меток сохраняем исходный порядок строк.
    groups = messages.sort_values('date', kind='stable').groupby('group_id', sort=True)
    dialogues = groups.text.agg(opening='first', text='\n'.join, utterances='size')
    assert dialogues.utterances.equals(split.utterances.reindex(dialogues.index))
    assert set(dialogues.index) == set(split.index)
    dialogues['split'] = split.split
    dialogues['label'] = (dialogues.utterances >= LONG_DIALOGUE).astype(int)
    return dialogues


def vectorize(train, test):
    options = dict(tokenizer=tokenize, token_pattern=None, lowercase=False)
    bow = CountVectorizer(**options)
    tfidf = TfidfVectorizer(**options)
    bow_train = bow.fit_transform(train)
    bow_test = bow.transform(test)
    tfidf_train = tfidf.fit_transform(train)
    tfidf_test = tfidf.transform(test)
    assert bow.vocabulary_ == tfidf.vocabulary_
    return bow_train, bow_test, tfidf_train, tfidf_test


def evaluate(x_train, x_test, y_train, y_test):
    weights = compute_sample_weight('balanced', y_train)
    models = {
        'Большинство': DummyClassifier(strategy='most_frequent').fit(x_train, y_train),
        'Multinomial NB': MultinomialNB().fit(x_train, y_train, sample_weight=weights),
        'Linear SVM': LinearSVC(class_weight='balanced', random_state=SEED).fit(x_train, y_train),
    }
    predictions = {}
    matrices = {}
    rows = []
    for name, model in models.items():
        pred = model.predict(x_test)
        predictions[name] = pred
        matrices[name] = confusion_matrix(y_test, pred, labels=LABELS)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, labels=LABELS, average='macro', zero_division=0,
        )
        rows.append([name, precision, recall, f1, accuracy_score(y_test, pred)])
    columns = ['Модель', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Accuracy']
    return pd.DataFrame(rows, columns=columns).set_index('Модель'), matrices, predictions


class BM25:
    """Инвертированный индекс: слово → {ID диалога: частота слова}."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.postings = defaultdict(dict)
        self.lengths = {}
        self.k1 = k1
        self.b = b
        for doc_id, text in documents.items():
            counts = Counter(tokenize(text))
            self.lengths[doc_id] = counts.total()
            for word, frequency in counts.items():
                self.postings[word][doc_id] = frequency
        self.n_docs = len(self.lengths)
        self.avg_length = sum(self.lengths.values()) / max(self.n_docs, 1)

    def search(self, query, top_n=5):
        scores = defaultdict(float)
        for word in dict.fromkeys(tokenize(query)):
            matches = self.postings.get(word)
            if not matches:
                continue
            df = len(matches)
            idf = log1p((self.n_docs - df + 0.5) / (df + 0.5))
            for doc_id, tf in matches.items():
                length_ratio = self.lengths[doc_id] / self.avg_length
                norm = self.k1 * (1 - self.b + self.b * length_ratio)
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:top_n]


def search_results(index, documents, query):
    query_words = set(tokenize(query))
    rows = []
    for doc_id, score in index.search(query):
        # Для вывода выбираем реплику с наибольшим покрытием слов запроса.
        snippet = max(documents[doc_id].splitlines(),
                      key=lambda line: len(query_words.intersection(tokenize(line))))
        rows.append((doc_id, score, snippet))
    return pd.DataFrame(rows, columns=['Диалог', 'BM25', 'Фрагмент'])


def topic_tokens(text):
    return [
        word for word in tokenize(text)
        if len(word) > 2 and word not in ENGLISH_STOP_WORDS and any(c.isalpha() for c in word)
    ]


def window_counts(documents, selected_words, window_size=110):
    """Диагональ XᵀX — частоты слов в окнах, остальные ячейки — совместные частоты."""
    word_ids = {word: i for i, word in enumerate(sorted(selected_words))}
    row_indices = []
    column_indices = []
    n_windows = 0
    for doc in documents:
        ids = [word_ids.get(word, -1) for word in doc]
        if not ids:
            continue
        for start in range(max(1, len(ids) - window_size + 1)):
            present = set(ids[start:start + window_size])
            present.discard(-1)
            row_indices.extend([n_windows] * len(present))
            column_indices.extend(present)
            n_windows += 1
    presence = csr_matrix(
        (np.ones(len(row_indices), dtype=np.int64), (row_indices, column_indices)),
        shape=(n_windows, len(word_ids)),
    )
    return word_ids, (presence.T @ presence).toarray(), n_windows


def topic_coherence(words, word_ids, counts, n_windows):
    """C_V: косинус NPMI-вектора слова с суммой векторов всех слов темы."""
    indices = [word_ids[word] for word in words]
    joint = counts[np.ix_(indices, indices)] / n_windows
    marginal = np.diag(joint)
    eps = 1e-12
    smoothed = np.clip(joint, eps, 1 - eps)
    npmi = (np.log(smoothed) - np.log(np.outer(marginal, marginal))) / -np.log(smoothed)
    np.fill_diagonal(npmi, 1.0)
    context = npmi.sum(axis=0)
    norms = np.linalg.norm(npmi, axis=1) * np.linalg.norm(context)
    return float(np.mean(np.divide(npmi @ context, norms, out=np.zeros_like(norms), where=norms > 0)))


def fit_topics(texts, topic_counts=range(2, 11)):
    documents = [topic_tokens(text) for text in texts]
    vectorizer = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                 min_df=10, max_df=0.5, max_features=5000)
    counts = vectorizer.fit_transform(' '.join(doc) for doc in documents)
    terms = vectorizer.get_feature_names_out()
    candidates = {}
    with threadpool_limits(limits=1):
        for k in topic_counts:
            model = LatentDirichletAllocation(
                n_components=k, learning_method='online', max_iter=12, random_state=SEED,
                doc_topic_prior=0.1, topic_word_prior=0.01,
            ).fit(counts)
            top_indices = np.argsort(-model.components_, axis=1)[:, :10]
            weights = model.components_ / model.components_.sum(axis=1, keepdims=True)
            candidates[k] = (terms[top_indices], np.take_along_axis(weights, top_indices, axis=1))

    relevant = {word for words, _ in candidates.values() for word in words.ravel()}
    word_ids, cooccurrences, n_windows = window_counts(documents, relevant)
    scores = {}
    for k, (words, _) in candidates.items():
        scores[k] = [topic_coherence(topic, word_ids, cooccurrences, n_windows) for topic in words]
    curve = pd.Series({k: np.mean(values) for k, values in scores.items()}, name='C_V')
    curve.index.name = 'K'
    best_k = int(curve.idxmax())
    words, weights = candidates[best_k]
    return curve, best_k, words, weights, scores[best_k], counts.shape, n_windows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Поиск Okapi BM25 по диалогам Ubuntu')
    parser.add_argument('query', help='Поисковый запрос')
    args = parser.parse_args()
    corpus = load_dialogues().text
    hits = search_results(BM25(corpus), corpus, args.query)
    print(hits.to_string(index=False) if not hits.empty else 'Совпадений нет.')
