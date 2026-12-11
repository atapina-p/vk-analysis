
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analysis.text_analysis import TOPICS


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"

POSTS_FILE = DATA_DIR / "raw" / "posts.csv"
SAMPLE_FILE = DATA_DIR / "samples" / "text_sample.csv"
LABELS_FILE = DATA_DIR / "labels" / "text_labels.csv"

SAMPLE_SIZE = 50
RANDOM_STATE = 42

CATEGORIES = list(TOPICS.keys())

LABEL_COLUMNS = [
    "user_id",
    "post_id",
    "true_topics",
    "true_persons",
    "true_organizations",
    "true_locations"
]


def load_sample():
    """Создаём выборку один раз, затем используем её повторно."""

    if SAMPLE_FILE.exists():
        return pd.read_csv(
            SAMPLE_FILE,
            sep=";",
            encoding="utf-8-sig",
            dtype=str
        ).fillna("").reset_index(drop=True)

    posts = pd.read_csv(
        POSTS_FILE,
        sep=";",
        encoding="utf-8-sig",
        dtype=str
    ).fillna("")

    required = {"user_id", "post_id", "text"}
    missing = required - set(posts.columns)

    if missing:
        st.error(f"В posts.csv отсутствуют колонки: {missing}")
        st.stop()

    # Не размечаем пустые публикации
    posts = posts[
        posts["text"].str.strip() != ""
    ].copy()

    # Убираем возможные дубли публикаций
    posts = posts.drop_duplicates(
        subset=["user_id", "post_id"]
    )

    if posts.empty:
        st.error("Нет публикаций с текстом.")
        st.stop()

    # Сначала берём по одной публикации каждого пользователя
    first_posts = (
        posts.groupby("user_id", group_keys=False)
        .sample(n=1, random_state=RANDOM_STATE)
    )

    if len(first_posts) > SAMPLE_SIZE:
        sample = first_posts.sample(
            n=SAMPLE_SIZE,
            random_state=RANDOM_STATE
        )
    else:
        remaining = posts.drop(first_posts.index)

        additional_count = min(
            SAMPLE_SIZE - len(first_posts),
            len(remaining)
        )

        additional = remaining.sample(
            n=additional_count,
            random_state=RANDOM_STATE
        )

        sample = pd.concat(
            [first_posts, additional],
            ignore_index=True
        )

    sample = sample.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    sample.to_csv(
        SAMPLE_FILE,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )

    return sample


def load_labels():
    """Загружаем уже сохранённые результаты."""

    if LABELS_FILE.exists():
        labels = pd.read_csv(
            LABELS_FILE,
            sep=";",
            encoding="utf-8-sig",
            dtype=str
        ).fillna("")

        for column in LABEL_COLUMNS:
            if column not in labels.columns:
                labels[column] = ""

        return labels[LABEL_COLUMNS]

    return pd.DataFrame(columns=LABEL_COLUMNS)


def parse_list(value):
    """Преобразуем сохранённую строку в список."""

    if not value:
        return []

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


def main():
    st.title("Разметка текстов VK")

    sample = load_sample()
    labels = load_labels()

    if sample.empty:
        st.warning("Выборка текстов пуста.")
        return

    if "text_index" not in st.session_state:
        st.session_state.text_index = 0

    index = min(st.session_state.text_index, len(sample) - 1)
    post = sample.iloc[index]

    mask = (
        (labels["user_id"] == post["user_id"])
        & (labels["post_id"] == post["post_id"])
    )

    saved = {
        column: ""
        for column in LABEL_COLUMNS
    }

    if mask.any():
        saved = labels.loc[mask].iloc[0].to_dict()

    count = len(labels)
    st.progress(min(count / len(sample), 1.0))
    st.write(f"Размечено: {count} из {len(sample)}")

    st.subheader(
        f"Публикация {index + 1} из {len(sample)}"
    )

    if mask.any():
        st.success("Эта публикация уже размечена.")

    # Показываем исходный текст публикации
    st.text_area(
        "Текст публикации:",
        value=post["text"],
        height=200,
        disabled=True,
        key=f"post_text_{index}"
    )

    # Восстанавливаем сохранённые категории
    previous_topics = parse_list(
        saved["true_topics"]
    )

    valid_topics = [
        topic
        for topic in previous_topics
        if topic in CATEGORIES
    ]

    st.subheader("1. Тематика текста")

    selected_topics = st.multiselect(
        "Выбери все подходящие темы:",
        options=CATEGORIES,
        default=valid_topics,
        key=f"text_topics_{index}"
    )

    undetermined = st.checkbox(
        "Ни одна категория не подходит",
        value="не определена" in previous_topics,
        key=f"text_undetermined_{index}"
    )

    st.divider()

    st.subheader("2. Именованные сущности")

    st.caption(
        "Указывай сущности, которые действительно "
        "упоминаются в тексте. "
        "Если сущностей нет, оставь поле пустым."
    )

    persons = st.text_input(
        "PER — люди (через запятую)",
        value=saved["true_persons"],
        placeholder="Иван Иванов, Пётр Петров",
        key=f"text_per_{index}"
    )

    organizations = st.text_input(
        "ORG — организации (через запятую)",
        value=saved["true_organizations"],
        placeholder="МГУ, Яндекс",
        key=f"text_org_{index}"
    )

    locations = st.text_input(
        "LOC — географические названия (через запятую)",
        value=saved["true_locations"],
        placeholder="Москва, Санкт-Петербург",
        key=f"text_loc_{index}"
    )

    st.divider()

    if st.button(
        "Сохранить и перейти к следующему",
        type="primary"
    ):
        if not selected_topics and not undetermined:
            st.warning(
                "Выбери хотя бы одну тему или "
                "отметь отсутствие подходящих тем."
            )

        elif selected_topics and undetermined:
            st.warning(
                "Нельзя одновременно выбрать темы "
                "и отметить их отсутствие."
            )

        else:
            new_row = {
                "user_id": post["user_id"],
                "post_id": post["post_id"],
                "true_topics": (
                    "не определена"
                    if undetermined
                    else ", ".join(selected_topics)
                ),
                "true_persons": persons.strip(),
                "true_organizations": organizations.strip(),
                "true_locations": locations.strip()
            }

            # Убираем предыдущую разметку этого поста
            labels = labels.loc[~mask]

            # Добавляем обновлённую
            labels = pd.concat(
                [labels, pd.DataFrame([new_row])],
                ignore_index=True
            )

            labels.to_csv(
                LABELS_FILE,
                sep=";",
                index=False,
                encoding="utf-8-sig"
            )

            if index < len(sample) - 1:
                st.session_state.text_index += 1
                st.rerun()
            else:
                st.success("Все тексты размечены!")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("← Назад") and index > 0:
            st.session_state.text_index -= 1
            st.rerun()

    with col2:
        if st.button("Следующая →") and index < len(sample) - 1:
            st.session_state.text_index += 1
            st.rerun()


if __name__ == "__main__":
    main()
