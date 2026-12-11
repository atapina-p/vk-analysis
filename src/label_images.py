from pathlib import Path
import pandas as pd
import streamlit as st
from text_analysis import TOPICS


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

SAMPLE_FILE = DATA_DIR / "photo_sample.csv"
IMAGE_LABELS_FILE = DATA_DIR / "image_labels.csv"
OCR_LABELS_FILE = DATA_DIR / "ocr_labels.csv"
OCR_FILE = DATA_DIR / "image_ocr_paddle.csv"

KEYS = ["user_id", "post_id", "photo_id"]

IMAGE_CATEGORIES = [
    "природа", "путешествия", "город", "архитектура",
    "море и пляж", "горы", "лес", "спорт",
    "фитнес", "велоспорт", "йога", "еда",
    "кофе", "ресторан", "животные", "кошки",
    "собаки", "музыка", "книги", "искусство",
    "технологии", "учёба", "работа", "мода",
    "автомобили", "дом и интерьер", "люди",
    "селфи", "друзья", "мероприятие",
    "скриншот", "мем", "рисунок",
    "портрет", "фотосессия", "групповое фото", "пара",
    "фото с питомцем", "праздник", "день рождения",
    "Новый год", "свадьба", "выпускной",
    "домашняя жизнь", "прогулка", "повседневное фото",
    "вечеринка", "фестиваль", "концерт",
    "коллаж", "открытка", "афиша", "скриншот переписки"
]

TEXT_CATEGORIES = list(TOPICS.keys())

IMAGE_COLUMNS = KEYS + ["true_categories"]

OCR_COLUMNS = KEYS + [
    "true_text",
    "true_topics",
    "true_persons",
    "true_organizations",
    "true_locations"
]


def read_csv(path, columns=None):
    """Читаем CSV или создаём пустую таблицу."""
    if path.exists():
        df = pd.read_csv(
            path,
            sep=";",
            encoding="utf-8-sig",
            dtype=str
        ).fillna("")

        if columns:
            for column in columns:
                if column not in df.columns:
                    df[column] = ""

        return df

    return pd.DataFrame(columns=columns or [])


def get_mask(df, photo):
    """Находим строку конкретной фотографии."""
    return (
        (df["user_id"] == photo["user_id"])
        & (df["post_id"] == photo["post_id"])
        & (df["photo_id"] == photo["photo_id"])
    )


def get_saved(df, photo, columns):
    """Получаем ранее сохранённую разметку."""
    mask = get_mask(df, photo)

    if mask.any():
        return df.loc[mask].iloc[0].to_dict()

    return {column: "" for column in columns}


def parse_categories(value):
    """Преобразуем строку категорий в список."""
    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


def save_label(df, photo, values, path):
    """Обновляем разметку одной фотографии."""
    mask = get_mask(df, photo)

    df = df.loc[~mask].copy()

    new_row = {
        **{key: photo[key] for key in KEYS},
        **values
    }

    df = pd.concat(
        [df, pd.DataFrame([new_row])],
        ignore_index=True
    )

    df.to_csv(
        path,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )

    return df


# Загрузка данных
st.title("Разметка фотографий VK")

photos = read_csv(SAMPLE_FILE)

if photos.empty:
    st.error("Файл photo_sample.csv отсутствует или пуст.")
    st.stop()

image_labels = read_csv(
    IMAGE_LABELS_FILE, IMAGE_COLUMNS
)

ocr_labels = read_csv(
    OCR_LABELS_FILE, OCR_COLUMNS
)

ocr_results = read_csv(OCR_FILE)

if "index" not in st.session_state:
    st.session_state.index = 0

index = min(st.session_state.index, len(photos) - 1)
photo = photos.iloc[index]

saved_image = get_saved(
    image_labels, photo, IMAGE_COLUMNS
)

saved_ocr = get_saved(
    ocr_labels, photo, OCR_COLUMNS
)

st.write(f"Фотография {index + 1} из {len(photos)}")
st.caption(
    f"Размечено изображений: {len(image_labels)} | "
    f"Размечено OCR: {len(ocr_labels)}"
)

# Показываем фотографию
image_path = Path(photo["file_path"])

if not image_path.is_absolute():
    image_path = DATA_DIR / image_path

if image_path.exists():
    st.image(str(image_path), use_container_width=True)
else:
    st.error(f"Изображение не найдено: {image_path}")


# Загружаем результат PaddleOCR для этой фотографии
ocr_prediction = ""

if not ocr_results.empty:
    ocr_mask = get_mask(ocr_results, photo)

    if ocr_mask.any():
        ocr_prediction = ocr_results.loc[
            ocr_mask, "ocr_text"
        ].iloc[0]


# Восстанавливаем старые категории
previous_image = parse_categories(
    saved_image["true_categories"]
)

previous_text = parse_categories(
    saved_ocr["true_topics"]
)


# Единая форма разметки
with st.form(key=f"photo_form_{index}"):

    st.subheader("1. Категории изображения")

    selected_image = st.multiselect(
        "Что изображено на фотографии?",
        options=IMAGE_CATEGORIES,
        default=[
            c for c in previous_image
            if c in IMAGE_CATEGORIES
        ]
    )

    no_image_category = st.checkbox(
        "Ни одна категория изображения не подходит",
        value="не определена" in previous_image
    )

    st.divider()

    st.subheader("2. Текст на изображении")

    true_text = st.text_area(
        "Перепиши текст с фотографии:",
        value=saved_ocr["true_text"],
        height=120,
        help="Если читаемого текста нет, оставь поле пустым."
    )

    st.divider()

    st.subheader("3. Анализ текста")

    selected_text = st.multiselect(
        "Какие темы отражает текст?",
        options=TEXT_CATEGORIES,
        default=[
            c for c in previous_text
            if c in TEXT_CATEGORIES
        ]
    )

    st.caption(
        "Если ни одна тема не подходит, оставь список пустым."
    )

    persons = st.text_input(
        "PER — люди",
        value=saved_ocr["true_persons"],
        placeholder="Иван Иванов, Пётр Петров"
    )

    organizations = st.text_input(
        "ORG — организации",
        value=saved_ocr["true_organizations"],
        placeholder="МГУ, Яндекс"
    )

    locations = st.text_input(
        "LOC — географические названия",
        value=saved_ocr["true_locations"],
        placeholder="Москва, Санкт-Петербург"
    )

    submitted = st.form_submit_button(
        "Сохранить и перейти к следующему",
        type="primary"
    )


# Показываем ответ OCR отдельно, чтобы не подсказывать
with st.expander("Посмотреть, что распознал PaddleOCR"):
    if ocr_prediction:
        st.text(ocr_prediction)
    else:
        st.write("Текст не найден или OCR ещё не запускался.")


# Сохранение
if submitted:

    if not selected_image and not no_image_category:
        st.warning(
            "Выбери категории изображения или отметь их отсутствие."
        )

    elif selected_image and no_image_category:
        st.warning(
            "Нельзя одновременно выбрать категории "
            "и отметить их отсутствие."
        )

    elif not true_text.strip() and (
        selected_text
        or persons.strip()
        or organizations.strip()
        or locations.strip()
    ):
        st.warning(
            "Нельзя размечать темы и сущности, "
            "если на изображении нет читаемого текста."
        )

    else:
        # Сохраняем категории изображения
        image_labels = save_label(
            image_labels,
            photo,
            {
                "true_categories": (
                    "не определена"
                    if no_image_category
                    else ", ".join(selected_image)
                )
            },
            IMAGE_LABELS_FILE
        )

        # Сохраняем разметку текста
        ocr_labels = save_label(
            ocr_labels,
            photo,
            {
                "true_text": true_text.strip(),
                "true_topics": ", ".join(selected_text),
                "true_persons": persons.strip(),
                "true_organizations": organizations.strip(),
                "true_locations": locations.strip()
            },
            OCR_LABELS_FILE
        )

        if index < len(photos) - 1:
            st.session_state.index += 1
            st.rerun()
        else:
            st.success("Все фотографии размечены!")


# Навигация
col1, col2 = st.columns(2)

with col1:
    if st.button("← Назад", disabled=index == 0):
        st.session_state.index -= 1
        st.rerun()

with col2:
    if st.button(
        "Следующая →",
        disabled=index == len(photos) - 1
    ):
        st.session_state.index += 1
        st.rerun()
