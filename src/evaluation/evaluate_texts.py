"""Оценка MiniLM и Natasha на вручную размеченных публикациях VK.

Вход: data/text_labels.csv и data/post_features.csv.
Выход: консольные метрики и data/text_evaluation.csv.
"""
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
KEYS = ["user_id", "post_id"]
FIELDS = {
    "Темы (MiniLM)": ("true_topics", "topics"),
    "PER (Natasha)": ("true_persons", "persons_mentioned"),
    "ORG (Natasha)": ("true_organizations", "organizations_mentioned"),
    "LOC (Natasha)": ("true_locations", "locations_mentioned"),
}


def load_csv(filename, required):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Сначала подготовь этот CSV.")
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"В {filename} отсутствуют колонки: {sorted(missing)}")
    if df.duplicated(KEYS).any():
        raise ValueError(f"В {filename} есть повторяющиеся пары user_id/post_id")
    return df


def as_set(value):
    """Сопоставляем без учёта регистра/лишних пробелов; не определена = пусто."""
    return {
        " ".join(part.casefold().split())
        for fragment in str(value).split(",")
        if (part := fragment.strip()) and part.casefold() != "не определена"
    }


def score_labels(df, truth_col, prediction_col):
    tp = fp = fn = exact = any_match = 0
    for truth, prediction in zip(df[truth_col], df[prediction_col]):
        true, pred = as_set(truth), as_set(prediction)
        tp += len(true & pred)
        fp += len(pred - true)
        fn += len(true - pred)
        exact += (true == pred)
        any_match += bool(true & pred)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = len(df)
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "exact": exact / n if n else 0.0,
        "any_match": any_match / n if n else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    }


def print_metrics(name, metrics):
    print(f"\n{name}")
    print(f"  Precision (micro): {metrics['precision']:.3f}")
    print(f"  Recall    (micro): {metrics['recall']:.3f}")
    print(f"  F1-score  (micro): {metrics['f1']:.3f}")
    print(f"  Exact Match:       {metrics['exact']:.3f}")
    print(f"  Хотя бы одно совпадение: {metrics['any_match']:.3f}")
    print(f"  TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}")


def evaluate(labels, predictions, keys=KEYS):
    if labels.duplicated(keys).any() or predictions.duplicated(keys).any():
        raise ValueError(f"Есть повторяющиеся ключи: {keys}")

    matched = labels.merge(predictions, on=keys, how="left", indicator=True, validate="one_to_one")
    missing = (matched["_merge"] == "left_only").sum()
    if missing:
        print(f"ВНИМАНИЕ: нет предсказаний для {missing} размеченных объектов — они исключены из метрик.")
    matched = matched.loc[matched["_merge"] == "both"].drop(columns="_merge").copy()
    print(f"Сопоставлено объектов: {len(matched)} из {len(labels)} размеченных")
    return matched


def main():
    labels = load_csv("labels/text_labels.csv", KEYS + [v[0] for v in FIELDS.values()])
    features = load_csv("features/post_features.csv", KEYS + [v[1] for v in FIELDS.values()])
    joined = evaluate(labels, features)
    if joined.empty:
        print("Нет совпадающих публикаций. Проверь user_id и post_id.")
        return

    print("\nОЦЕНКА ОБЫЧНЫХ ТЕКСТОВ VK")
    for name, (truth, pred) in FIELDS.items():
        print_metrics(name, score_labels(joined, truth, pred))
        joined[f"match_{truth}"] = [
            as_set(a) == as_set(b) for a, b in zip(joined[truth], joined[pred])
        ]

    output = DATA_DIR / "evaluation" / "text_evaluation.csv"
    joined.to_csv(output, sep=";", index=False, encoding="utf-8-sig")
    print(f"\nСравнение построчно: {output}")


if __name__ == "__main__":
    main()
