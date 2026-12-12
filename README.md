# VK Analysis

## Возможности

- **Сбор данных:** `vk_collect.py` — анкеты, публикации, фотографии через VK API.
- **Анализ публикаций:** `text_analysis.py` — Sentence Transformers (MiniLM) для тематик и Natasha для именованных сущностей.
- **Анализ изображений:** `image_analysis.py` — SigLIP 2 для визуальных категорий с возможностью не присваивать тему.
- **Распознавание текста:** `ocr_paddle.py` — PaddleOCR PP-OCRv5, русский язык.
- **Анализ OCR-текста:** `ocr_text_analysis.py` — тематическая разметка и сущности в распознанном тексте.
- **Разметка и оценка:** `label_images.py`, `label_texts.py`, `evaluate_images.py`.


## Запуск (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Настройте `CLIENT_ID`, `REDIRECT_URI` и список профилей, для которых есть разрешение на обработку, в `src/vk_collect.py`.

```powershell
python -m src.collection.vk_collect
python -m src.utils.make_sample
python -m src.analysis.text_analysis
python -m src.analysis.image_analysis
python -m src.analysis.ocr_paddle
python -m src.analysis.ocr_text_analysis
```

Разметка и оценка:

```powershell
python -m streamlit run src/evaluation/label_images.py
python -m streamlit run src/evaluation/label_texts.py
python -m src.evaluation.evaluate_images
python -m src.evaluation.evaluate_ocr_texts
python -m src.evaluation.evaluate_texts
```

Перед запуском проверьте значения `INPUT_FILE`, `PHOTO_LIMIT` и пути выходных CSV в каждом скрипте: классификация изображений и OCR должны использовать одну и ту же зафиксированную выборку (`photo_sample.csv`), если проводится сравнение. Для текстового анализа пустые публикации пропускаются, а исходный `posts.csv` сохраняется без удаления строк.

## Данные и ограничения

CSV используют разделитель `;`. Связи между таблицами осуществляются через `user_id`, `post_id`, `photo_id`. Данные участников, изображения, тексты, ручная разметка и таблицы с идентификаторами хранятся локально в `data/` и не должны попадать в публичный GitHub.
