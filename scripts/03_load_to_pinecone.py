# scripts/03_load_to_pinecone.py
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# 1. Створюємо індекс (якщо не існує) і підключаємося до нього.
# create_index чекає, поки індекс буде готовий до роботи.
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Створюємо індекс {INDEX_NAME}...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
else:
    print(f"Індекс {INDEX_NAME} уже існує")

index = pc.Index(INDEX_NAME)

# 2. Завантажуємо дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

# Рядок i у parquet має відповідати рядку i в embeddings.npy
if embeddings.shape != (len(df), VECTOR_DIM):
    raise ValueError(
        f"Очікували ембеддинги {(len(df), VECTOR_DIM)}, отримали {embeddings.shape}. "
        "Запустіть 02_embed.py ще раз."
    )
print(f"Статей: {len(df)}, ембеддинги: {embeddings.shape}")

# Запит upsert обмежений 2 MB. Вектори йдуть у JSON як текст, і з повною точністю
# 200 записів займають близько 3.4 MB. 6 знаків після коми вміщуються в ліміт,
# а похибка (до 0.0000005 на координату) на пошук практично не впливає.
embeddings = np.round(embeddings.astype(np.float64), 6)


# 3. Формуємо запис для Pinecone
def make_record(i: int, row) -> dict:
    return {
        "id": f"paper_{i}",
        "values": embeddings[i].tolist(),
        "metadata": {
            "arxiv_id": row.id,
            "title":    row.title,
            "abstract": row.abstract[:500],
            "authors":  row.authors[:200],
            "year":     int(row.year),  # numpy.int64 -> звичайний int
            "category": row.category,
        },
    }


# 4. Завантажуємо батчами. Повторний запуск безпечний:
# записи з тими самими id перезаписуються, а не дублюються.
rows = list(df.itertuples(index=False))
for start in tqdm(range(0, len(rows), BATCH_SIZE), desc="Завантаження в Pinecone"):
    batch = [
        make_record(start + offset, row)
        for offset, row in enumerate(rows[start:start + BATCH_SIZE])
    ]
    index.upsert(vectors=batch)

# 5. Нові записи з'являються у статистиці із затримкою, тому чекаємо до 60 с
for _ in range(30):
    total = index.describe_index_stats().total_vector_count
    if total >= len(df):
        break
    time.sleep(2)

print(f"Векторів в індексі: {total} (очікували {len(df)})")