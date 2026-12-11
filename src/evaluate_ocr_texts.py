"""Оценка OCR и последующего MiniLM/Natasha по ручной разметке фото.

Вход: data/ocr_labels.csv, data/image_ocr_paddle.csv, data/ocr_features.csv.
Выход: консольные метрики и data/ocr_text_evaluation.csv.
"""
from pathlib import Path
import re
import pandas as pd

from evaluate_texts import FIELDS, print_metrics, score_labels

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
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
    combined = labels.merge(predictions, on=KEYS, how="left", indicator=True, validate="one_to_one")
    absent = (combined["_merge"] == "left_only").sum()
    print(f"\n{name}: совпало {len(combined) - absent} из {len(labels)} размеченных фото")
    if absent:
        print(f"ВНИМАНИЕ: {absent} фото ещё не обработаны; они НЕ считаются отказами модели.")
    return combined.loc[combined["_merge"] == "both"].drop(columns="_merge").copy()


def normalize_text(text):
    """Для CER/WER выравниваем пробелы, но оставляем регистр и пунктуацию."""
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
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def evaluate_recognition(joined):
    chars_errors = chars_total = words_errors = words_total = 0
    correct_absence = false_text = missed_text = detected_text = 0
    for truth, prediction in zip(joined["true_text"], joined["ocr_text"]):
        true, pred = normalize_text(truth), normalize_text(prediction)
        if not true:
            if pred:
                false_text += 1
            else:
                correct_absence += 1
            continue
        if not pred:
            missed_text += 1
        else:
            detected_text += 1
        chars_errors += levenshtein(true, pred)
        chars_total += len(true)
        words_errors += levenshtein(true.split(), pred.split())
        words_total += len(true.split())

    print(f"  С текстом, модель нашла текст: {detected_text}")
    print(f"  С текстом, модель пропустила текст: {missed_text}")
    print(f"  Без текста, модель верно отказалась: {correct_absence}")
    print(f"  Без текста, ложное обнаружение: {false_text}")
    if chars_total:
        print(f"  CER: {chars_errors / chars_total:.3f}")
        print(f"  WER: {words_errors / words_total:.3f}")
        print("  CER/WER рассчитаны только на фото с эталонным текстом.")
    else:
        print("  CER/WER: среди совпавших фото нет эталонного текста.")


def main():
    labels = read_csv("ocr_labels.csv", KEYS + ["true_text"] + [v[0] for v in FIELDS.values()])

    # 1. Проверяем качество самого PaddleOCR.
    raw_ocr = read_csv("image_ocr_paddle.csv", KEYS + ["ocr_text"])
    raw_ocr = raw_ocr[KEYS + ["ocr_text"]]
    recognition = matched_only(labels, raw_ocr, "PaddleOCR")
    if not recognition.empty:
        evaluate_recognition(recognition)

    # 2. Проверяем MiniLM и Natasha на реальных результатах PaddleOCR.
    features = read_csv("ocr_features.csv", KEYS + [v[1] for v in FIELDS.values()])
    features = features[KEYS + [v[1] for v in FIELDS.values()] + (["nlp_analyzed"] if "nlp_analyzed" in features else [])]
    joined = matched_only(labels, features, "MiniLM и Natasha после OCR")
    if joined.empty:
        print("Нет совпадающих OCR-текстов для оценки NLP.")
        return

    if "nlp_analyzed" in joined:
        skipped = (joined["nlp_analyzed"].str.casefold() != "true").sum()
        print(f"  NLP не запускался из-за короткого/пустого OCR-текста: {skipped}")
        print("  Такие объекты учитываются с пустыми предсказаниями — это качество всей цепочки.")

    for name, (truth, prediction) in FIELDS.items():
        print_metrics(name, score_labels(joined, truth, prediction))

    output = DATA_DIR / "ocr_text_evaluation.csv"
    joined.to_csv(output, sep=";", index=False, encoding="utf-8-sig")
    print(f"\nСравнение построчно: {output}")


if __name__ == "__main__":
    main()
