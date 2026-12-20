# scripts/01_prepare_data.py
import json
import os
import random
import pandas as pd
from tqdm import tqdm

INPUT_FILE  = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
# True:  випадкова вибірка з усього файлу (різні роки й категорії)
# False: перші MAX_RECORDS записів, як у початковому скрипті (переважно 2007 рік)
RANDOM_SAMPLE = True
SEED = 42

os.makedirs("data", exist_ok=True)

def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])

def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    # Запасний варіант: сирий рядок авторів
    return paper.get("authors", "").replace("\n", " ")

def to_record(line: str) -> dict | None:
    paper = json.loads(line)
    abstract = paper.get("abstract", "").strip()
    title    = paper.get("title", "").strip()

    # Пропускаємо записи без анотації або заголовка
    if not abstract or not title:
        return None

    # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
    # Беремо першу як основну
    primary_category = paper.get("categories", "unknown").split()[0]

    return {
        "id":       paper["id"],
        "title":    title.replace("\n", " ").strip(),
        "abstract": abstract.replace("\n", " ").strip(),
        "authors":  format_authors(paper),
        "year":     extract_year(paper),
        "category": primary_category,
    }

# Reservoir sampling: один прохід по файлу без завантаження його в пам'ять,
# кожна стаття має однаковий шанс потрапити у вибірку
rng = random.Random(SEED)
records = []
seen = 0
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Читаємо датасет"):
        line = line.strip()
        if not line:
            continue
        seen += 1
        if len(records) < MAX_RECORDS:
            record = to_record(line)
            if record:
                records.append(record)
        elif not RANDOM_SAMPLE:
            break
        else:
            slot = rng.randrange(seen)
            if slot < MAX_RECORDS:
                record = to_record(line)
                if record:
                    records[slot] = record

df = pd.DataFrame(records)
print(f"\nЗавантажено статей: {len(df)}")
print("\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print("\nРозподіл за роками:")
print(df["year"].value_counts().sort_index().tail(10))
print("\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
