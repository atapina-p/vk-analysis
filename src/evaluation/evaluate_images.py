from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"

LABELS_FILE = DATA_DIR / "labels" / "image_labels.csv"
PREDICTIONS_FILE = DATA_DIR / "features" / "image_features_siglip.csv"
OUTPUT_FILE = DATA_DIR / "evaluation" / "image_evaluation.csv"

KEYS = ["user_id", "post_id", "photo_id"]


def parse_categories(value):
    if pd.isna(value):
        return set()
    categories = {
        category.strip()
        for category in str(value).split(",")
        if category.strip()
    }
    categories.discard("не определена")
    return categories


def main():
    labels = pd.read_csv(
        LABELS_FILE,
        sep=";",
        encoding="utf-8-sig",
        dtype=str
    )
    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        sep=";",
        encoding="utf-8-sig",
        dtype=str
    )
    for df, column in [
        (labels, "true_categories"),
        (predictions, "image_topics")
    ]:
        required = set(KEYS + [column])
        if not required.issubset(df.columns):
            raise ValueError(f"Отсутствуют колонки: {required - set(df.columns)}")

        if df.duplicated(KEYS).any():
            raise ValueError("Обнаружены повторяющиеся идентификаторы фото")
    # Сопоставляем фотографии
    comparison = labels.merge(
        predictions,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )
    missing = comparison["_merge"] != "both"
    if missing.any():
        raise ValueError(
            f"Для {missing.sum()} размеченных фотографий "
            "не найдены предсказания модели"
        )
    comparison["true_set"] = comparison["true_categories"].apply(
        parse_categories
    )
    comparison["pred_set"] = comparison["image_topics"].apply(
        parse_categories
    )
    true_sets = comparison["true_set"].tolist()
    pred_sets = comparison["pred_set"].tolist()
    classes = sorted(set().union(*true_sets, *pred_sets))
    if classes:
        mlb = MultiLabelBinarizer(classes=classes)
        y_true = mlb.fit_transform(true_sets)
        y_pred = mlb.transform(pred_sets)
        precision = precision_score(
            y_true, y_pred, average="micro", zero_division=0
        )
        recall = recall_score(
            y_true, y_pred, average="micro", zero_division=0
        )
        f1 = f1_score(
            y_true, y_pred, average="micro", zero_division=0
        )
    else:
        precision = recall = f1 = 0.0

    comparison["exact_match"] = [
        true == pred
        for true, pred in zip(true_sets, pred_sets)
    ]

    comparison["has_match"] = [
        bool(true & pred)
        for true, pred in zip(true_sets, pred_sets)
    ]

    comparison["topic_detected"] = [
        bool(pred) for pred in pred_sets
    ]

    comparison["correct_rejection"] = [
        not true and not pred
        for true, pred in zip(true_sets, pred_sets)
    ]

    comparison["false_rejection"] = [
        bool(true) and not pred
        for true, pred in zip(true_sets, pred_sets)
    ]

    coverage = comparison["topic_detected"].mean()
    exact_match = comparison["exact_match"].mean()

    print("\nРЕЗУЛЬТАТЫ ОЦЕНКИ SIGLIP 2")
    print("-" * 40)

    print("Фотографий:", len(comparison))
    print(f"Precision (micro): {precision:.3f}")
    print(f"Recall (micro):    {recall:.3f}")
    print(f"F1-score (micro):  {f1:.3f}")
    print(f"Exact Match:       {exact_match:.3f}")
    print(f"Coverage:          {coverage:.3f}")
    print(f"At least one match: {comparison['has_match'].mean():.3f}")

    print("\nОтказы от классификации:")
    print(
        "Правильных:",
        comparison["correct_rejection"].sum()
    )
    print(
        "Ошибочных:",
        comparison["false_rejection"].sum()
    )

    output = comparison[
        KEYS + [
            "true_categories",
            "image_topics",
            "exact_match",
            "has_match",
            "topic_detected",
            "correct_rejection",
            "false_rejection"
        ]
    ]
    output.to_csv(
        OUTPUT_FILE,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
    print("\nСравнение сохранено в:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
