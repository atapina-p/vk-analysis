from pathlib import Path
import pandas as pd
from natasha import Segmenter, NewsEmbedding, NewsNERTagger
from sentence_transformers import SentenceTransformer
from src.analysis.text_analysis import (
    TOPICS,
    MODEL_NAME,
    MIN_SIMILARITY,
    MAX_TOPICS,
    find_entities
)

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"

INPUT_FILE = DATA_DIR / "features" / "image_ocr_paddle.csv"
OUTPUT_FILE = DATA_DIR / "features" / "ocr_features.csv"

MIN_TEXT_LENGTH = 5

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Файл не найден: {INPUT_FILE}")
    photos = pd.read_csv(
        INPUT_FILE,
        sep=";",
        encoding="utf-8-sig",
        dtype={
            "user_id": str,
            "post_id": str,
            "photo_id": str
        }
    )
    required = {
        "user_id", "post_id", "photo_id",
        "file_path", "ocr_text"
    }
    if not required.issubset(photos.columns):
        raise ValueError(
            f"Отсутствуют колонки: {required - set(photos.columns)}"
        )
    photos["ocr_text"] = (
        photos["ocr_text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    valid_mask = photos["ocr_text"].str.len() >= MIN_TEXT_LENGTH
    valid_texts = photos.loc[valid_mask, "ocr_text"].tolist()
    print("Всего изображений:", len(photos))
    print("Текстов для анализа:", len(valid_texts))
    if valid_texts:
        print("Загружаем MiniLM...")
        model = SentenceTransformer(MODEL_NAME)
        print("Загружаем Natasha...")
        segmenter = Segmenter()
        ner_tagger = NewsNERTagger(NewsEmbedding())
        topic_names = list(TOPICS)
        topic_vectors = model.encode(
            list(TOPICS.values()),
            normalize_embeddings=True
        )
        text_vectors = model.encode(
            valid_texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )
    else:
        text_vectors = []
    result_rows = []
    text_index = 0
    for _, photo in photos.iterrows():
        content = photo["ocr_text"]
        topics = []
        best_score = None
        entities = {
            "PER": [],
            "ORG": [],
            "LOC": []
        }
        # Анализируем только достаточно длинный текст
        if len(content) >= MIN_TEXT_LENGTH:
            scores = text_vectors[text_index] @ topic_vectors.T
            text_index += 1

            best_score = round(float(max(scores)), 3)

            ranked = sorted(
                range(len(scores)),
                key=lambda j: scores[j],
                reverse=True
            )
            topics = [
                topic_names[j]
                for j in ranked
                if scores[j] >= MIN_SIMILARITY
            ][:MAX_TOPICS]
            entities = find_entities(
                content,
                segmenter,
                ner_tagger
            )
        result_rows.append({
            "user_id": photo["user_id"],
            "post_id": photo["post_id"],
            "photo_id": photo["photo_id"],
            "file_path": photo["file_path"],
            "ocr_text": content,
            "topics": ", ".join(topics),
            "similarity_max": best_score,
            "persons_mentioned": ", ".join(entities["PER"]),
            "organizations_mentioned": ", ".join(entities["ORG"]),
            "locations_mentioned": ", ".join(entities["LOC"]),
            "nlp_analyzed": len(content) >= MIN_TEXT_LENGTH
        })
    columns = [
        "user_id", "post_id", "photo_id", "file_path",
        "ocr_text", "topics", "similarity_max",
        "persons_mentioned", "organizations_mentioned",
        "locations_mentioned", "nlp_analyzed"
    ]
    result = pd.DataFrame(result_rows, columns=columns)
    result.to_csv(
        OUTPUT_FILE,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
    print("\nАнализ завершён!")
    print("Всего строк:", len(result))
    print("Проанализировано текстов:", valid_mask.sum())
    print("Результат сохранён:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
