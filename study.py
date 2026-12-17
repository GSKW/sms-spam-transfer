"""Три фильтра, проверка переноса и разбор ошибок на двух коллекциях SMS."""

import argparse
import csv
import json
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from datasets import RESULTS, load, template

KEYWORDS = set(
    "free winner won cash prize claim urgent offer win award awarded guaranteed "
    "congrats congratulations selected bonus".split()
)
MODELS = ("rules", "bayes", "logreg")
THRESHOLD = 0.5
SEED = 42


def folds(data):
    x, y = zip(*data)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    groups = [template(s) for s in x]
    return [[data[i] for i in ids] for _, ids in cv.split(x, y, groups)]


def vectorizer(data):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit([s for s, _ in data])


def count_unknown(vec, texts, labels):
    """Доля считается по всем вхождениям, в том числе повторным."""
    counts = Counter()
    tokenize = vec.build_tokenizer()
    for s, y in zip(texts, labels):
        tokens = tokenize(s)
        group = "spam" if y else "ham"
        counts[group + "_tokens"] += len(tokens)
        counts[group + "_unknown"] += sum(t not in vec.vocabulary_ for t in tokens)
    return counts


def predict(train, test, fixed=None, counts=None, ablate=None):
    if {template(s) for s, _ in train} & {template(s) for s, _ in test}:
        raise ValueError("Шаблоны обучения и теста пересеклись")
    x, y = zip(*train)
    t, b = zip(*test)
    vec = fixed if fixed is not None else vectorizer(train)
    train_x, test_x = vec.transform(x), vec.transform(t)
    rules = [bool(KEYWORDS.intersection(re.findall(r"\w+", s))) for s in t]
    nb = MultinomialNB(alpha=0.1).fit(train_x, y)
    lr = LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(train_x, y)
    if counts is not None:
        counts.update(count_unknown(vec, t, b))
    if ablate is not None:
        # Диагностика после просмотра ошибок. Оставляем все остальные веса,
        # пары слов, нормировку TF-IDF и порог неизменными.
        score = lr.decision_function(test_x)
        for word in ("cash", "life"):
            j = vec.vocabulary_[word]
            modified = score - test_x[:, j].toarray().ravel() * lr.coef_[0, j]
            ablate[word] = dict(
                coefficient=round(float(lr.coef_[0, j]), 6),
                fp=int(np.sum((modified >= 0) & (np.asarray(b) == 0))),
                fn=int(np.sum((modified < 0) & (np.asarray(b) == 1))),
            )
    return np.column_stack(
        [b, rules, nb.predict_proba(test_x)[:, 1], lr.predict_proba(test_x)[:, 1]]
    )


def rotate(parts, base, n, **kwargs):
    """Тестируем каждую часть один раз. В обучение добавляем n следующих по кругу."""
    if not 1 <= n < len(parts):
        raise ValueError("Недопустимое число обучающих частей")
    predictions = []
    for i, test in enumerate(parts):
        extra = [row for j in range(1, n + 1) for row in parts[(i + j) % len(parts)]]
        predictions.append(predict(base + extra, test, **kwargs))
    return np.vstack(predictions)


def by_participant(uci, exais, owners):
    """Четыре новых участника на тест и четыре других для дообучения."""
    output, sizes = [], []
    for i in range(5):
        test_users = {u for u in range(1, 21) if (u - 1) % 5 == i}
        train_users = {u for u in range(1, 21) if (u - 1) % 5 == (i + 1) % 5}
        test = [(s, y) for s, y in exais if min(owners[s]) in test_users]
        excluded = {template(s) for s, _ in exais if owners[s] & test_users}
        extra = [(s, y) for s, y in exais
                 if owners[s] & train_users and template(s) not in excluded]
        assert all(not owners[s] & test_users for s, _ in extra)
        output.append(predict(uci + extra, test))
        sizes.append(len(extra))
    assert sum(map(len, output)) == len(exais)
    return np.vstack(output), sizes


def metrics(y, score, threshold=THRESHOLD):
    h = score >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, h, labels=[0, 1]).ravel())
    return dict(
        tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tp + tn) / len(y),
        precision=tp / (tp + fp), recall=tp / (tp + fn), fpr=fp / (tn + fp),
        f1=2 * tp / (2 * tp + fp + fn), auc=roc_auc_score(y, score),
    )


def words(data, predictions, corpus):
    """Примеры выбраны после просмотра результатов. Один текст учитывается один раз на слово."""
    tokens = [set(re.findall(r"\w\w+", s)) for s, _ in data]
    assert np.array_equal(predictions[:, 0], [y for _, y in data])
    for term in ("cash", "customer", "life", "call", "free", "acct", "bal"):
        mask = np.array([term in row for row in tokens])
        y = predictions[mask, 0]
        h = predictions[mask, 3] >= THRESHOLD
        yield dict(
            dataset=corpus, word=term, total=len(y), spam=int(y.sum()),
            ham=int(len(y) - y.sum()), fp=int(np.sum(h & (y == 0))),
            fn=int(np.sum(~h & (y == 1))),
            **{f"with_{w}": sum({term, w} <= t for t in tokens)
               for w in ("claim", "prize", "acct", "atm")},
        )


def save_csv(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v
                             for k, v in row.items()})


def length_checks(dataset, messages, predictions):
    """Длина после нормализации, с пробелами. Метрики логистической регрессии."""
    assert np.array_equal(predictions[:, 0], [y for _, y in messages])
    short = np.array([len(s) < 100 for s, _ in messages])
    for name, mask in (("under_100", short), ("100_plus", ~short)):
        yield dict(dataset=dataset, length=name,
                   **metrics(predictions[mask, 0], predictions[mask, 3]))


def thresholds(predictions):
    """Оценки модели на ExAIS до дообучения. Различается только порог."""
    for k in range(1, 10):
        threshold = k / 10
        yield dict(threshold=threshold,
                   **metrics(predictions[:, 0], predictions[:, 3], threshold))


def run(offline=False):
    a, b, owners, audit = load(offline)
    uci_folds, ex_folds = folds(a), folds(b)
    rows = []

    def record(name, out, k=0, only_lr=False):
        for j, model in enumerate(MODELS, 1):
            if only_lr and model != "logreg":
                continue
            values = metrics(out[:, 0], out[:, j])
            rows.append(dict(scenario=name, model=model, local_mean=k, **values))
        print(f"{name:20s} F1 (LR) = {rows[-1]['f1']:.2%}", flush=True)

    oov_a, oov_b, ablated = Counter(), Counter(), {}
    internal = rotate(uci_folds, [], 4, counts=oov_a)
    record("uci", internal)
    fixed = vectorizer(a)
    external = predict(a, b, fixed=fixed, counts=oov_b, ablate=ablated)
    record("transfer", external)
    # Для каждого варианта обучения собираем прогнозы на всех тех же входящих SMS.
    # Порядок проверочных текстов в rotate совпадает с порядком частей ExAIS.
    per_word = []

    def word_errors(stage, texts, out):
        for r in words(texts, out, "ExAIS"):
            per_word.append(dict(scenario=stage, word=r["word"], ham=r["ham"], spam=r["spam"],
                                 fp=r["fp"], fn=r["fn"]))

    word_errors("transfer", b, external)
    ordered_exais = sum(ex_folds, [])
    for k in range(1, 5):
        stage = f"local_{20*k}"
        adapted = rotate(ex_folds, a, k)
        record(stage, adapted, k * len(b) / 5)
        word_errors(stage, ordered_exais, adapted)
    refitted = rotate(ex_folds, a, 1, fixed=fixed)
    record("fixed_tfidf_20", refitted, len(b) / 5, True)
    word_errors("fixed_tfidf_20", ordered_exais, refitted)
    user_out, sizes = by_participant(a, b, owners)
    record("other_users", user_out, sum(sizes) / len(sizes))
    rates = metrics(internal[:, 0], internal[:, 3])
    p = sum(y for s, y in b) / len(b)
    tp = p * rates["recall"]
    fp = (1 - p) * rates["fpr"]
    audit["f1_if_only_prevalence_changed"] = round(2 * tp / (p + tp + fp), 8)
    audit["ablation"] = ablated
    audit["additional_examples_by_user_split"] = sizes
    audit["unknown_tokens"] = {"UCI": oov_a, "ExAIS": oov_b}
    RESULTS.mkdir(exist_ok=True)
    save_csv("metrics.csv", rows)
    save_csv("word_errors.csv", per_word)
    save_csv("length.csv", list(length_checks("UCI", sum(uci_folds, []), internal))
             + list(length_checks("ExAIS", b, external)))
    save_csv("thresholds.csv", list(thresholds(external)))
    save_csv("words.csv", list(words(sum(uci_folds, []), internal, "UCI"))
             + list(words(b, external, "ExAIS")))
    (RESULTS / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Читать ZIP только с диска")
    with threadpool_limits(limits=1):
        run(parser.parse_args().offline)
