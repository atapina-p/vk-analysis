"""VK MVP: подробные признаки открытых профилей с согласия участников."""
# перед запуском выполнить pip install requests

import base64
import csv
import hashlib
import secrets
import webbrowser
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlencode, urlparse, parse_qs

import requests

# Настройки
CLIENT_ID = "54884850"
USER_IDS = ["greengaz", "zyatmsk", "hakayamak", "id1234608", "bogdanovfv1664", "novomakes",
            "pechenu", "id346424755", "kristoferteleradiolove", "id3398882", "rdtkachev",
            "ryzhiy_negodyay", "id62342812", "sperber85"]  # Профили участников исследования
POSTS_LIMIT = 30
REDIRECT_URI = "http://localhost"
VERSION = "5.199"

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
PHOTOS_DIR = DATA_DIR / "photos"

def authorize():
    """Авторизация VK ID: браузер -> код -> пользовательский токен."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode()).digest()
    ).decode().rstrip("=")
    state = secrets.token_urlsafe(16)
    result = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            query = parse_qs(urlparse(self.path).query)
            result.update({key: values[0] for key, values in query.items()})
            valid = urlparse(self.path).path == "/" and result.get("state") == state and bool(result.get("code"))
            self.send_response(200 if valid else 400)
            self.end_headers()
            self.wfile.write(b"Return to PyCharm")

        def log_message(self, *args):
            pass

    params = {
        "response_type": "code", "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI, "state": state,
        "code_challenge": challenge, "code_challenge_method": "S256",
    }
    with HTTPServer(("127.0.0.1", 80), Handler) as server:
        server.timeout = 120
        print("Открываю VK ID в браузере...")
        webbrowser.open("https://id.vk.ru/authorize?" + urlencode(params))
        server.handle_request()

    if result.get("state") != state or not result.get("code") or not result.get("device_id"):
        raise RuntimeError("Не получен корректный ответ авторизации VK ID")

    response = requests.post("https://id.vk.ru/oauth2/auth", data={
        "grant_type": "authorization_code", "client_id": CLIENT_ID,
        "code": result["code"], "code_verifier": verifier,
        "redirect_uri": REDIRECT_URI, "device_id": result["device_id"],
        "state": state,
    }, timeout=15)
    response.raise_for_status()
    token = response.json().get("access_token")
    if not token:
        raise RuntimeError("VK ID не вернул access_token")
    print("Авторизация успешна!\n")
    return token


def vk(method, token, **params):
    """Запрос к VK API. При ошибке возвращаем её текст без раскрытия токена."""
    response = requests.get(
        f"https://api.vk.ru/method/{method}",
        params={**params, "access_token": token, "v": VERSION},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        error = data["error"]
        raise RuntimeError(f"{error['error_code']}: {error['error_msg']}")
    return data["response"]


def text(value):
    """Превращаем строку или словарь VK в понятный текст."""
    if isinstance(value, dict):
        return str(value.get("title") or value.get("name") or "")
    return str(value or "")


def main():
    token = authorize()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    post_rows = []
    photo_rows = []
    # Порядок колонок в CSV с анкетными данными
    columns = [
        "user_id", "name", "first_name", "last_name", "profile_url", "bdate",
        "city", "country", "home_town", "occupation", "universities",
        "interests", "activities", "music", "movies", "books", "games",
        "about", "status", "wall_status", "wall_total", "posts_loaded",
        "photo_count", "video_count", "other_attachments"
    ]
    fields = (
        "screen_name,bdate,city,country,home_town,occupation,education,universities,"
        "interests,activities,music,movies,books,games,about,status,personal"
    )

    for user_id in USER_IDS:
        print(f"Обрабатывается пользователь: {user_id}")
        try:
            users = vk("users.get", token, user_ids=str(user_id), fields=fields)
            if not users:
                print("Профиль не найден")
                continue
            user = users[0]
        except (RuntimeError, requests.RequestException) as error:
            print("Анкета недоступна:", error)
            continue


        first_name = user.get("first_name", "")
        last_name = user.get("last_name", "")
        name = f"{first_name} {last_name}".strip()
        row = {column: "" for column in columns}
        row.update({
            "user_id": user.get("id", user_id),
            "name": name,
            "first_name": first_name,
            "last_name": last_name,
            "profile_url": "https://vk.com/" + str(user.get("screen_name") or f"id{user_id}"),
        })


        # Анкета
        profile_fields = [
            ("bdate", "Дата рождения"),
            ("city", "Город"), ("country", "Страна"),
            ("home_town", "Родной город"), ("occupation", "Занятие"),
            ("interests", "Интересы"), ("activities", "Деятельность"),
            ("music", "Любимая музыка (из анкеты)"),
            ("movies", "Фильмы"), ("books", "Книги"),
            ("games", "Игры"), ("about", "О себе"),
            ("status", "Статус"),
        ]
        for key, label in profile_fields:
            item = text(user.get(key))
            if item:
                row[key] = item

        university_names = []
        for university in user.get("universities") or []:
            university_name = university.get("name", "")
            if university_name:
                university_names.append(university_name)
        row["universities"] = ", ".join(dict.fromkeys(university_names))

        # Стена
        try:
            wall = vk("wall.get", token, owner_id=user["id"], count=POSTS_LIMIT)
            posts = wall.get("items", [])
            row["wall_status"] = "доступна"
            row["wall_total"] = wall.get("count", "")
            row["posts_loaded"] = len(posts)
            attachments = Counter(
                attachment.get("type", "unknown")
                for post in posts for attachment in post.get("attachments", [])
            )
            row["photo_count"] = attachments.get("photo", 0)
            row["video_count"] = attachments.get("video", 0)
            row["other_attachments"] = ", ".join(
                f"{kind}: {count}" for kind, count in attachments.items()
                if kind not in ("photo", "video")
            )
            if attachments:
                summary = ", ".join(f"{kind}: {count}" for kind, count in attachments.items())

            # Сохраняем исходные тексты отдельно
            saved_photos = set()
            user_folder = PHOTOS_DIR / str(user["id"])
            for index, post in enumerate(posts, 1):
                post_id = post["id"]
                date = (
                    datetime.fromtimestamp(post["date"]).strftime("%Y-%m-%d")
                    if post.get("date")
                    else ""
                )
                content = post.get("text", "")

                post_rows.append({
                    "user_id": user["id"],
                    "post_id": post_id,
                    "date": date,
                    "text": content
                })

                # Скачиваем только фотографии, прикреплённые к этим постам.
                for attachment in post.get("attachments", []):
                    if attachment.get("type") != "photo":
                        continue
                    photo = attachment.get("photo", {})
                    photo_id = photo.get("id")
                    owner_id = photo.get("owner_id")
                    filename = f"{owner_id}_{photo_id}"
                    photo_key = (owner_id, photo_id)
                    if photo_key in saved_photos:
                        continue
                    sizes = photo.get("sizes", [])
                    if not sizes:
                        continue
                    best_size = max(sizes, key=lambda size: size.get("width", 0) * size.get("height", 0))
                    photo_url = best_size.get("url")
                    if not photo_url:
                        continue

                    try:
                        response = requests.get(photo_url, timeout=20)
                        response.raise_for_status()
                        content_type = response.headers.get("Content-Type", "").lower()
                        if "image/jpeg" in content_type:
                            extension = ".jpg"
                        elif "image/png" in content_type:
                            extension = ".png"
                        elif "image/webp" in content_type:
                            extension = ".webp"
                        else:
                            print("  Неизвестный формат изображения, пропускаем")
                            continue
                        user_folder.mkdir(parents=True, exist_ok=True)
                        existing_file = None
                        for extension in [".jpg", ".png", ".webp"]:
                            path = user_folder / f"{filename}{extension}"
                            if path.exists():
                                existing_file = path
                                break
                        if existing_file:
                            file_path = existing_file
                        else:
                            response = requests.get(photo_url, timeout=20)
                            response.raise_for_status()
                            content_type = response.headers.get("Content-Type", "").lower()
                            if "image/jpeg" in content_type:
                                extension = ".jpg"
                            elif "image/png" in content_type:
                                extension = ".png"
                            elif "image/webp" in content_type:
                                extension = ".webp"
                            else:
                                continue
                            file_path = user_folder / f"{filename}{extension}"
                            file_path.write_bytes(response.content)
                        saved_photos.add(photo_key)
                        relative_path = file_path.relative_to(DATA_DIR)
                        photo_rows.append({
                            "user_id": user["id"],
                            "post_id": post_id,
                            "photo_id": photo_id,
                            "file_path": relative_path.as_posix()
                        })
                    except requests.RequestException as error:
                        print("Не удалось скачать фотографию:", error)
        except (RuntimeError, requests.RequestException) as error:
            print("  Стена недоступна:", error)
            row["wall_status"] = "недоступна"
        print(f"Пользователь {user_id}: готов")

    # Три независимых источника данных, связь между ними — user_id и post_id.
    for filename, headers, data in [
        ("users.csv", columns, rows),
        ("posts.csv", ["user_id", "post_id", "date", "text"], post_rows),
        ("photos.csv", ["user_id", "post_id", "photo_id", "file_path"], photo_rows),
    ]:
        with open(DATA_DIR / filename, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=headers, delimiter=";")
            writer.writeheader()
            writer.writerows(data)
        print(f"Сохранён {filename}: {len(data)} строк")


if __name__ == "__main__":
    main()
