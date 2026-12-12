from pathlib import Path
from collections import Counter
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
FEATURES_DIR = DATA_DIR / "features"
OUTPUT_FILE = FEATURES_DIR / "user_features.csv"


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    return pd.read_csv(
        path,
        sep=";",
        encoding="utf-8-sig",
        dtype=str
    ).fillna("")


def split_values(value):
    return [
        item.strip()
        for item in str(value).split(",")
        if item.strip() and item.strip() != "не определена"
    ]


def main():
    users = load_csv(RAW_DIR / "users.csv")
    posts = load_csv(RAW_DIR / "posts.csv")
    photos = load_csv(RAW_DIR / "photos.csv")

    post_features = load_csv(
        FEATURES_DIR / "post_features.csv"
    )
    image_features = load_csv(
        FEATURES_DIR / "image_features_siglip.csv"
    )
    ocr_results = load_csv(
        FEATURES_DIR / "image_ocr_paddle.csv"
    )
    ocr_features = load_csv(
        FEATURES_DIR / "ocr_features.csv"
    )

    if users["user_id"].duplicated().any():
        raise ValueError("Повторяющиеся user_id в users.csv")

    if posts.duplicated(["user_id", "post_id"]).any():
        raise ValueError("Повторяющиеся публикации")

    if photos.duplicated(
        ["user_id", "post_id", "photo_id"]
    ).any():
        raise ValueError("Повторяющиеся фотографии")

    post_features = post_features.drop_duplicates(
        ["user_id", "post_id"]
    )
    image_features = image_features.drop_duplicates(
        ["user_id", "post_id", "photo_id"]
    )
    ocr_results = ocr_results.drop_duplicates(
        ["user_id", "post_id", "photo_id"]
    )
    ocr_features = ocr_features.drop_duplicates(
        ["user_id", "post_id", "photo_id"]
    )

    profile_fields = [
        "bdate", "city", "country", "home_town",
        "occupation", "universities", "interests",
        "activities", "music", "movies", "books",
        "games", "about", "status"
    ]
    result_rows = []
    for _, user in users.iterrows():
        user_id = user["user_id"]
        user_posts = posts[posts["user_id"] == user_id]
        user_photos = photos[photos["user_id"] == user_id]
        text_data = post_features[
            post_features["user_id"] == user_id
        ]
        image_data = image_features[
            image_features["user_id"] == user_id
        ]
        ocr_data = ocr_results[
            ocr_results["user_id"] == user_id
        ]
        ocr_nlp = ocr_features[
            ocr_features["user_id"] == user_id
        ]

        text_topics = Counter()
        image_topics = Counter()
        ocr_topics = Counter()
        for value in text_data["topics"]:
            text_topics.update(split_values(value))
        for value in image_data["image_topics"]:
            image_topics.update(split_values(value))
        for value in ocr_nlp["topics"]:
            ocr_topics.update(split_values(value))
        entity_counts = {}
        for column, name in [
            ("persons_mentioned", "persons_count"),
            ("organizations_mentioned", "organizations_count"),
            ("locations_mentioned", "locations_count")
        ]:
            entity_counts[name] = sum(
                len(split_values(value))
                for value in text_data[column]
            )

        row = {
            "user_id": user_id,  # Удалим перед сохранением
            "profile_fields_filled": sum(
                bool(str(user.get(field, "")).strip())
                for field in profile_fields
            ),
            "posts_total": len(user_posts),
            "posts_with_text": sum(
                bool(value.strip())
                for value in user_posts["text"]
            ),
            "posts_analyzed": len(text_data),
            "photos_total": len(user_photos),
            "photos_analyzed": len(image_data),
            "photos_classified": sum(
                bool(split_values(value))
                for value in image_data["image_topics"]
            ),
            "ocr_images_analyzed": len(ocr_data),
            "ocr_images_with_text": sum(
                bool(value.strip())
                for value in ocr_data["ocr_text"]
            ),
            "text_topics": ", ".join(
                topic for topic, count
                in text_topics.most_common(3)
            ),
            "image_topics": ", ".join(
                topic for topic, count
                in image_topics.most_common(3)
            ),
            "ocr_topics": ", ".join(
                topic for topic, count
                in ocr_topics.most_common(3)
            ),
            **entity_counts
        }
        result_rows.append(row)
    result = pd.DataFrame(result_rows)
    result.insert(0, "participant_id", range(1, len(result) + 1))
    result = result.drop(columns=["user_id"])
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        OUTPUT_FILE,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
    print("Пользователей:", len(result))
    print("Сохранено:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
