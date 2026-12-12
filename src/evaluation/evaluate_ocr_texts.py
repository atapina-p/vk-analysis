from pathlib import Path
import re
import pandas as pd
from src.evaluation.evaluate_texts import FIELDS, print_metrics, score_labels


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
KEYS = ["user_id", "post_id", "photo_id"]


def read_csv(filename, required):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Сначала подготовь этот CSV.")
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"В {filename} отсутствуют колонки: {sorted(missing)}")
    if df.duplicated(KEYS).any():
        raise ValueError(f"В {filename} есть повторяющиеся фотографии по ID")
    return df


def matched_only(labels, predictions, name):
    combined = labels.merge(
        predictions,
        on=KEYS,
        how="left",
        indicator=True,
        validate="one_to_one"
    )
    absent = (combined["_merge"] == "left_only").sum()
    if absent:
        print(
            f"ВНИМАНИЕ: {absent} фото ещё не обработаны; "
            f"они НЕ считаются отказами модели."
        )
    return combined.loc[
        combined["_merge"] == "both"
    ].drop(columns="_merge").copy()


def normalize_text(text):
    value = re.sub(r"\s+", " ", str(text)).strip()
    return "" if value == "[текст не найден]" else value

def levenshtein(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb)
            ))
        previous = current
    return previous[-1]

def evaluate_recognition(joined):
    chars_errors = chars_total = 0
    words_errors = words_total = 0
    correct_absence = false_text = 0
    missed_text = detected_text = 0
    detected_flags = []
    exact_flags = []
    cer_values = []
    wer_values = []

    for truth, prediction in zip(joined["true_text"], joined["ocr_text"]):
        true = normalize_text(truth)
        pred = normalize_text(prediction)
        detected_flags.append(bool(true) == bool(pred))
        exact_flags.append(true == pred)
        if not true:
            if pred:
                false_text += 1
            else:
                correct_absence += 1
            cer_values.append(float("nan"))
            wer_values.append(float("nan"))
            continue
        if not pred:
            missed_text += 1
        else:
            detected_text += 1
        char_errors = levenshtein(true, pred)
        word_errors = levenshtein(true.split(), pred.split())
        chars_errors += char_errors
        chars_total += len(true)
        words_errors += word_errors
        words_total += len(true.split())
        cer_values.append(round(char_errors / len(true), 3))
        wer_values.append(round(word_errors / len(true.split()), 3))
    joined = joined.copy()
    joined["text_detected_correctly"] = detected_flags
    joined["text_exact_match"] = exact_flags
    joined["text_cer"] = cer_values
    joined["text_wer"] = wer_values
    print(f"  С текстом, модель нашла текст: {detected_text}")
    print(f"  С текстом, модель пропустила текст: {missed_text}")
    print(f"  Без текста, модель верно отказалась: {correct_absence}")
    print(f"  Без текста, ложное обнаружение: {false_text}")
    if chars_total:
        print(f"  CER: {chars_errors / chars_total:.3f}")
        print(f"  WER: {words_errors / words_total:.3f}")
    else:
        print("  CER/WER: среди совпавших фото нет эталонного текста.")
    return joined

def normalize_labels(value):
    if not str(value).strip():
        return set()
    return {
        label.strip().casefold()
        for label in re.split(r"[,;]", str(value))
        if label.strip()
    }

def add_nlp_match_flags(joined):
    joined = joined.copy()
    for name, (truth_col, pred_col) in FIELDS.items():
        true_sets = joined[truth_col].apply(normalize_labels)
        pred_sets = joined[pred_col].apply(normalize_labels)
        if "Темы" in name:
            prefix = "topics"
        elif "PER" in name:
            prefix = "per"
        elif "ORG" in name:
            prefix = "org"
        elif "LOC" in name:
            prefix = "loc"
        else:
            prefix = name.lower().replace(" ", "_")
        joined[f"{prefix}_exact_match"] = [
            true == pred
            for true, pred in zip(true_sets, pred_sets)
        ]
        joined[f"{prefix}_has_match"] = [
            bool(true & pred)
            for true, pred in zip(true_sets, pred_sets)
        ]
    return joined

def main():
    labels = read_csv(
        "labels/ocr_labels.csv",
        KEYS + ["true_text"] + [v[0] for v in FIELDS.values()]
    )
    raw_ocr = read_csv(
        "features/image_ocr_paddle.csv",
        KEYS + ["ocr_text"]
    )
    raw_ocr = raw_ocr[KEYS + ["ocr_text"]]
    recognition = matched_only(
        labels, raw_ocr, "PaddleOCR"
    )
    if not recognition.empty:
        recognition = evaluate_recognition(recognition)
    features = read_csv(
        "features/ocr_features.csv",
        KEYS + [v[1] for v in FIELDS.values()]
    )
    feature_columns = (
        KEYS
        + [v[1] for v in FIELDS.values()]
        + (["nlp_analyzed"] if "nlp_analyzed" in features else [])
    )
    features = features[feature_columns]
    joined = matched_only(
        labels, features, "MiniLM и Natasha после OCR"
    )
    if joined.empty:
        print("Нет совпадающих OCR-текстов для оценки NLP.")
        return
    if "nlp_analyzed" in joined:
        skipped = (
            joined["nlp_analyzed"].str.casefold() != "true"
        ).sum()
        print(f"NLP не запускался из-за короткого/пустого OCR-текста: {skipped}")
    for name, (truth, prediction) in FIELDS.items():
        print_metrics(
            name,
            score_labels(joined, truth, prediction)
        )
    joined = add_nlp_match_flags(joined)
    if not recognition.empty:
        ocr_columns = KEYS + [
            "ocr_text",
            "text_detected_correctly",
            "text_exact_match",
            "text_cer",
            "text_wer"
        ]
        joined = joined.merge(
            recognition[ocr_columns],
            on=KEYS,
            how="left",
            validate="one_to_one"
        )
    output = DATA_DIR / "evaluation" / "ocr_text_evaluation.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(
        output,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
    print(f"\nСравнение построчно: {output}")


if __name__ == "__main__":
    main()
