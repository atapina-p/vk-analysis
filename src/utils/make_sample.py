from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"

INPUT_FILE = DATA_DIR / "raw" / "photos.csv"
OUTPUT_FILE = DATA_DIR / "samples" / "photo_sample.csv"

SAMPLE_SIZE = 50
RANDOM_STATE = 42


def main():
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

    # Убираем повторные записи одной фотографии
    photos = photos.drop_duplicates(
        subset=["user_id", "photo_id"]
    )

    # Оставляем только существующие файлы
    photos = photos[
        photos["file_path"].apply(
            lambda path: (DATA_DIR / str(path)).is_file()
        )
    ]

    if len(photos) < SAMPLE_SIZE:
        raise ValueError("Недостаточно фотографий для выборки")

    sample = (
        photos.groupby("user_id", group_keys=False)
        .sample(n=1, random_state=RANDOM_STATE)
    )
    remaining = photos.drop(sample.index)
    extra_count = SAMPLE_SIZE - len(sample)
    if extra_count < 0:
        raise ValueError(
            "Количество пользователей превышает размер выборки"
        )
    extra = remaining.sample(
        n=extra_count,
        random_state=RANDOM_STATE
    )
    sample = pd.concat([sample, extra])
    sample = sample.sample(
        frac=1,
        random_state=RANDOM_STATE
    )
    sample.to_csv(
        OUTPUT_FILE,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
    print("Выбрано фотографий:", len(sample))
    print("Пользователей:", sample["user_id"].nunique())
    print("Файл сохранён:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
