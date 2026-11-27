from pathlib import Path
import shutil

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def clear_data():
    if not DATA_DIR.exists():
        print("Папка data отсутствует.")
        return

    shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir()
    print("Папка data очищена.")


if __name__ == "__main__":
    clear_data()
