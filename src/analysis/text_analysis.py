"""Извлечение тем и упомянутых сущностей из posts.csv.

Вход: posts.csv (разделитель ;, колонки user_id, post_id, date, text).
Выход: post_features.csv (одна строка на пост, без исходного текста).
"""

import pandas as pd
from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter
from sentence_transformers import SentenceTransformer
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"

INPUT_FILE = DATA_DIR / "raw" / "posts.csv"
OUTPUT_FILE = DATA_DIR / "features" / "post_features.csv"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MIN_SIMILARITY = 0.40
MAX_TOPICS = 5

# Фразы задают смысл категорий. Их можно менять и дополнять.
TOPICS = {
    # Образование и профессиональная деятельность
    "образование": "учёба, университет, школа, экзамены, лекции и обучение",
    "программирование": "программирование, Python, написание кода, разработка программ",
    "искусственный интеллект": "нейросети, машинное обучение, искусственный интеллект и анализ данных",
    "технологии": "новые технологии, гаджеты, смартфоны, компьютеры и электроника",
    "наука": "научные открытия, исследования, эксперименты и достижения науки",
    "работа": "работа, профессия, карьера, офис, коллеги и рабочие задачи",
    "бизнес": "предпринимательство, стартапы, собственный бизнес и развитие компании",

    # Хобби, культура и развлечения
    "музыка": "музыка, музыкальные группы, песни, концерты и исполнители",
    "кино": "кино, фильмы, сериалы, актёры и кинематограф",
    "книги": "чтение книг, литература, писатели, романы и рассказы",
    "видеоигры": "компьютерные игры, видеоигры, игровые приставки и гейминг",
    "настольные игры": "настольные игры, шахматы, карточные игры и игровые вечера",
    "искусство": "живопись, музеи, выставки, картины и современное искусство",
    "театр": "театр, спектакли, актёрская игра, балет и театральные постановки",
    "фотография": "фотография, фотосессии, фотокамеры и искусство фотографии",
    "творчество": "рисование, рукоделие, создание украшений и творческие увлечения",

    # Спорт и активный отдых
    "спорт": "спорт, спортивные соревнования, команды, спортсмены и чемпионаты",
    "фитнес": "тренажёрный зал, силовые тренировки, фитнес и физические упражнения",
    "бег": "пробежки, марафоны, беговые тренировки и соревнования по бегу",
    "велоспорт": "велосипеды, велопрогулки, велопоходы и велосипедные тренировки",
    "йога": "йога, растяжка, асаны, гибкость и занятия йогой",
    "туризм": "пешие походы, палатки, горные маршруты и отдых на природе",

    # Путешествия и места
    "путешествия": "путешествия, туристические поездки, отпуск и посещение новых мест",
    "городская жизнь": "прогулки по городу, городские мероприятия, кафе и интересные места",
    "природа": "леса, горы, озёра, природные пейзажи и прогулки на природе",

    # Быт и образ жизни
    "еда": "еда, кулинария, приготовление блюд, рецепты и домашняя кухня",
    "рестораны": "рестораны, кафе, кофейни, гастрономия и посещение заведений",
    "мода": "мода, стиль одежды, модные коллекции, аксессуары и модные образы",
    "красота": "макияж, косметика, уход за внешностью и косметические средства",
    "дом и интерьер": "домашний уют, ремонт, мебель, дизайн интерьера и обустройство дома",
    "покупки": "шопинг, магазины, покупки, товары, скидки и приобретения",

    # Общество и коммуникация
    "друзья и общение": "встречи с друзьями, общение, совместные прогулки и дружеские мероприятия",
    "семья": "семейные встречи, родственники, семейные праздники и традиции",
    "отношения": "романтические отношения, свидания, любовь и отношения между людьми",
    "психология": "психология, эмоции, саморазвитие, мотивация и личностный рост",
    "общество": "общественные события, социальные проблемы и жизнь общества",

    # Другие интересы
    "животные": "домашние питомцы, кошки, собаки, уход за животными и животный мир",
    "автомобили": "автомобили, вождение, машины, автоспорт и автомобильная техника",
    "финансы": "личные финансы, сбережения, инвестиции, экономика и управление деньгами",
    "история": "исторические события, исторические личности, прошлое и изучение истории"
}



def find_entities(text, segmenter, ner_tagger):
    """Natasha распознаёт упоминания персон, организаций и мест."""
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_ner(ner_tagger)

    entities = {"PER": [], "ORG": [], "LOC": []}
    for span in doc.spans:
        if span.type in entities and span.text not in entities[span.type]:
            entities[span.type].append(span.text)
    return entities


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Файл с публикациями не найден: {INPUT_FILE}")
    # Читаем исходные посты
    posts = pd.read_csv(INPUT_FILE, sep=";", encoding="utf-8-sig", dtype={"user_id": str, "post_id": str})
    required = {"user_id", "post_id", "date", "text"}
    if not required.issubset(posts.columns):
        raise ValueError(f"В posts.csv необходимы колонки: {sorted(required)}")

    posts["text"] = posts["text"].fillna("").astype(str)

    total_posts = len(posts)

    posts["text"] = posts["text"].str.strip()
    posts = posts[posts["text"] != ""].copy()
    posts = posts.reset_index(drop=True)
    print("Публикаций с текстом:", len(posts))
    print("Пустых публикаций:", total_posts - len(posts))
    print("Всего:", total_posts)

    # Загружаем готовые NLP-модели (при первом запуске потребуется интернет)
    print("Загружаем модель для определения тем...")
    model = SentenceTransformer(MODEL_NAME)
    print("Загружаем модель для поиска сущностей...")
    segmenter = Segmenter()
    ner_tagger = NewsNERTagger(NewsEmbedding())

    topic_names = list(TOPICS)
    topic_vectors = model.encode(list(TOPICS.values()), normalize_embeddings=True)
    # Сравниваем каждый пост с описаниями тем
    text_vectors = model.encode(posts["text"].tolist(), normalize_embeddings=True, show_progress_bar=True)

    result_rows = []
    for index, post in posts.iterrows():
        content = post["text"].strip()
        found_topics = []
        best_score = ""
        entities = {"PER": [], "ORG": [], "LOC": []}

        if content:
            scores = text_vectors[index] @ topic_vectors.T
            best_score = round(float(max(scores)), 3)
            ranked = sorted(range(len(scores)), key=lambda j: scores[j], reverse=True)
            found_topics = [
                topic_names[j] for j in ranked
                if scores[j] >= MIN_SIMILARITY
            ][:MAX_TOPICS]
            entities = find_entities(content, segmenter, ner_tagger)

        result_rows.append({
            "user_id": post["user_id"],
            "post_id": post["post_id"],
            "date": post["date"],
            "topics": ", ".join(found_topics),
            "similarity_max": best_score,
            "persons_mentioned": ", ".join(entities["PER"]),
            "organizations_mentioned": ", ".join(entities["ORG"]),
            "locations_mentioned": ", ".join(entities["LOC"]),
        })

    # Сохраняем результаты отдельно от исходного текста
    result = pd.DataFrame(result_rows, columns=[
        "user_id", "post_id", "date", "topics", "similarity_max",
        "persons_mentioned", "organizations_mentioned", "locations_mentioned"
    ])
    result.to_csv(OUTPUT_FILE, sep=";", index=False, encoding="utf-8-sig")
    print(f"Готово! Сохранено {len(result)} строк в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
