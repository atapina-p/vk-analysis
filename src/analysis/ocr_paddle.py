from pathlib import Path
import pandas as pd
from paddleocr import PaddleOCR
from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"

INPUT_FILE = DATA_DIR / "samples" / "photo_sample.csv"
OUTPUT_FILE = DATA_DIR / "features" / "image_ocr_paddle.csv"

PHOTO_LIMIT = None
MIN_CONFIDENCE = 0.5
MAX_IMAGE_SIDE = 1280

def prepare_image(image_path):
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail(
            (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
            Image.Resampling.LANCZOS
        )
        return image.copy()

def main():
    if not INPUT_FILE.exists():
        print("Файл photo_sample.csv не найден!")
        return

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

    if PHOTO_LIMIT is not None:
        photos = photos.head(PHOTO_LIMIT)

    print("Количество фотографий:", len(photos))
    print("Загружаем PaddleOCR PP-OCRv5...")

    ocr = PaddleOCR(
        lang="ru",
        ocr_version="PP-OCRv5",
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=2,
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="eslav_PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )

    result_rows = []
    for _, photo in photos.iterrows():
        image_path = DATA_DIR / str(photo["file_path"])
        if not image_path.is_file():
            print("Файл не найден:", image_path)
            continue
        try:
            results = ocr.predict(str(image_path))
            fragments = []
            confidences = []
            for result in results:
                texts = result["rec_texts"]
                scores = result["rec_scores"]
                for text, score in zip(texts, scores):
                    if score >= MIN_CONFIDENCE and text.strip():
                        fragments.append(text.strip())
                        confidences.append(float(score))

            recognized_text = " ".join(fragments)

            mean_confidence = (
                round(sum(confidences) / len(confidences), 3)
                if confidences
                else None
            )

            result_rows.append({
                "user_id": photo["user_id"],
                "post_id": photo["post_id"],
                "photo_id": photo["photo_id"],
                "file_path": photo["file_path"],
                "has_text": bool(recognized_text),
                "ocr_text": recognized_text,
                "text_fragments_count": len(fragments),
                "ocr_confidence": mean_confidence
            })

            print(
                f"Фото {photo['photo_id']}: "
                f"{recognized_text[:100] or '[текст не найден]'}"
            )

        except Exception as error:
            print("Ошибка обработки:", image_path, error)

    columns = [
        "user_id",
        "post_id",
        "photo_id",
        "file_path",
        "has_text",
        "ocr_text",
        "text_fragments_count",
        "ocr_confidence"
    ]
    result = pd.DataFrame(result_rows, columns=columns)
    result.to_csv(
        OUTPUT_FILE,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
    print("\nАнализ завершён!")
    print("Обработано фотографий:", len(result))
    print("Результаты сохранены:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
