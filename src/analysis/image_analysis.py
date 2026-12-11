from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from transformers import pipeline


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"

INPUT_FILE = DATA_DIR / "samples" / "photo_sample.csv"
OUTPUT_FILE = DATA_DIR / "features" / "image_features_siglip.csv"

MODEL_NAME = "google/siglip2-base-patch16-224"
TOP_K = 3
MIN_SCORE = 0.005
PHOTO_LIMIT = None

IMAGE_TOPICS = {
    "природа": "a photo of a natural landscape",
    "путешествия": "a photo of a tourist attraction",
    "город": "a photo of a city street",
    "архитектура": "a photo of a beautiful building",
    "море и пляж": "a photo of a beach and the sea",
    "горы": "a photo of mountains",
    "лес": "a photo of a forest",

    "спорт": "a photo of people playing sports",
    "фитнес": "a photo of a gym workout",
    "велоспорт": "a photo of a bicycle or cycling",
    "йога": "a photo of someone practicing yoga",

    "еда": "a photo of food",
    "кофе": "a photo of coffee",
    "ресторан": "a photo of a restaurant interior",

    "животные": "a photo of an animal",
    "кошки": "a photo of a cat",
    "собаки": "a photo of a dog",

    "музыка": "a photo of a concert or musical instruments",
    "книги": "a photo of books",
    "искусство": "a photo of a painting or an art exhibition",

    "технологии": "a photo of a computer or electronic devices",
    "учёба": "a photo of a classroom or study materials",
    "работа": "a photo of an office workspace",

    "мода": "a photo of fashionable clothing",
    "автомобили": "a photo of a car",
    "дом и интерьер": "a photo of a room interior",

    "люди": "a photo of people",
    "селфи": "a selfie photograph of a person",
    "друзья": "a group photo of friends",
    "мероприятие": "a photo of a party or celebration",

    "скриншот": "a screenshot with text and graphics",
    "мем": "an internet meme with text",
    "рисунок": "a digital illustration or drawing"
}

IMAGE_TOPICS.update({
    "портрет": "a portrait photograph of a person posing for the camera",
    "фотосессия": "a professional photoshoot with a person posing",
    "групповое фото": "a group photo of several people posing together",
    "пара": "a photograph of two people posing together",
    "фото с питомцем": "a photograph of a person with their pet",

    "праздник": "a photo of a festive celebration with decorations",
    "день рождения": "a birthday celebration with a cake and balloons",
    "Новый год": "a Christmas or New Year celebration with a decorated tree",
    "свадьба": "a wedding celebration with a bride and groom",
    "выпускной": "a graduation ceremony with students in graduation gowns",

    "домашняя жизнь": "a casual photograph of everyday life at home",
    "прогулка": "a person walking outdoors in a park or city",
    "повседневное фото": "a casual everyday snapshot taken with a phone",

    "вечеринка": "a party with people dancing and celebrating",
    "фестиваль": "a crowded outdoor festival with people and decorations",
    "концерт": "a live music concert with performers on stage",

    "коллаж": "a photo collage made of several pictures",
    "открытка": "a digital greeting card with decorative text",
    "афиша": "an event poster with printed text and graphics",
    "скриншот переписки": "a screenshot of a text message conversation"
})


def main():
    if not INPUT_FILE.exists():
        print("Файл photo_sample.csv не найден!")
        return

    photos = pd.read_csv(
        INPUT_FILE,
        sep=";",
        encoding="utf-8-sig",
        dtype={"user_id": str, "post_id": str, "photo_id": str}
    )

    if PHOTO_LIMIT is not None:
        photos = photos.head(PHOTO_LIMIT)

    print("Количество фотографий:", len(photos))
    print("Загружаем CLIP...")

    classifier = pipeline(
        task="zero-shot-image-classification",
        model=MODEL_NAME,
        device=-1  # CPU
    )

    descriptions = list(IMAGE_TOPICS.values())
    labels = {
        description: topic
        for topic, description in IMAGE_TOPICS.items()
    }
    result_rows = []
    for _, photo in photos.iterrows():
        image_path = DATA_DIR / photo["file_path"]
        if not image_path.is_file():
            print("Файл не найден:", image_path)
            continue
        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
            predictions = classifier(
                image,
                candidate_labels=descriptions
            )
            best_prediction = predictions[0]
            top_category = labels[best_prediction["label"]]
            top_score = float(best_prediction["score"])
            accepted_predictions = [
                prediction
                for prediction in predictions
                if prediction["score"] >= MIN_SCORE
            ]
            accepted_predictions = accepted_predictions[:TOP_K]
            topics = [
                labels[prediction["label"]]
                for prediction in accepted_predictions
            ]
            scores = [
                float(prediction["score"])
                for prediction in accepted_predictions
            ]
            topic_detected = len(topics) > 0
            if topic_detected:
                classification_status = "classified"
            else:
                classification_status = "undetermined"

            result_rows.append({
                "user_id": photo["user_id"],
                "post_id": photo["post_id"],
                "photo_id": photo["photo_id"],
                "file_path": photo["file_path"],
                "image_topics": ", ".join(topics) if topics else "не определена",
                "top_category": top_category,
                "top_score": round(top_score, 8),
                "top_scores": ", ".join(f"{score:.8f}" for score in scores),
                "topic_detected": topic_detected,
                "classification_status": classification_status
            })

            print(
                f"Фото {photo['photo_id']}: "
                f"{', '.join(topics)}"
            )

        except (OSError, ValueError, UnidentifiedImageError) as error:
            print("Ошибка обработки:", image_path, error)
    columns = [
        "user_id", "post_id", "photo_id", "file_path",
        "image_topics", "top_category", "top_score",
        "top_scores", "topic_detected", "classification_status"
    ]
    result = pd.DataFrame(result_rows, columns=columns)
    result.to_csv(
        OUTPUT_FILE,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
    print("Всего изображений:", len(result))
    print("Тематика определена:", result["topic_detected"].sum())
    print("Тематика не определена:", (~result["topic_detected"]).sum())
    print("Результат сохранён:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
