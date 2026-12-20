# scripts/04_search.py
import os
from datetime import date
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

QUERY_SEMANTIC = "teaching machines to recognize objects in pictures"
QUERY_FILTERED = "reinforcement learning"

# 1. Підключення до індексу, модель і локальні дані
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

# Запит треба кодувати так само, як статті у 02_embed.py: вектор токена [CLS].
# SentenceTransformer(MODEL_NAME) взяв би mean pooling, тобто інші вектори.
model = SentenceTransformer(modules=[
    models.Transformer(MODEL_NAME, max_seq_length=512),
    models.Pooling(768, pooling_mode="cls"),
])

df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract
embeddings = np.load("embeddings/embeddings.npy")
full_abstracts = dict(zip(df["id"], df["abstract"]))

# 2. Кодування запиту
def encode_query(text: str) -> np.ndarray:
    return model.encode(text, normalize_embeddings=True, convert_to_numpy=True)

def check_embeddings() -> None:
    """Перевіряємо, що embeddings.npy створено з цих статей і цим способом."""
    if len(df) != len(embeddings):
        raise ValueError("Кількість статей і ембеддингів різна: перезапустіть 02 і 03.")
    paper = df.iloc[0]
    vector = encode_query(paper["title"] + " [SEP] " + paper["abstract"])
    if float(vector @ embeddings[0]) < 0.99:
        raise ValueError(
            "Ембеддинги не відповідають моделі або датасету: "
            "перезапустіть 02_embed.py і 03_load_to_pinecone.py."
        )

def search(query: str, flt: dict | None = None) -> list:
    params = {
        "vector": encode_query(query).tolist(),
        "top_k": TOP_K,
        "include_metadata": True,
    }
    if flt:
        params["filter"] = flt
    return index.query(**params).matches

def show(title: str, matches: list) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")
    if not matches:
        print("Нічого не знайдено: у вибірці немає статей, що відповідають фільтру.")
    for rank, match in enumerate(matches, 1):
        meta = match.metadata
        # Повна анотація є в parquet; якщо її там немає, беремо уривок з метаданих
        abstract = full_abstracts.get(meta["arxiv_id"], meta["abstract"])
        print(f"{rank}. [{match.score:.4f}] {meta['title']}")
        print(f"   {meta['category']} | {int(meta['year'])} | arXiv:{meta['arxiv_id']}")
        print(f"   {abstract[:200]}...\n")

check_embeddings()

# 3. Чистий семантичний пошук
semantic = search(QUERY_SEMANTIC)
show(f"Семантичний пошук: {QUERY_SEMANTIC!r}", semantic)

# 4. Пошук із фільтрацією: запит однаковий, відрізняється лише фільтр
year_from = date.today().year - 5
print(f"\nУ вибірці статті за {df['year'].min()}-{df['year'].max()} роки; "
      f"під фільтр A підпадає "
      f"{((df['year'] >= year_from) & (df['category'] == 'cs.LG')).sum()}, "
      f"під фільтр B {(df['year'] < 2015).sum()}")

result_a = search(QUERY_FILTERED, {
    "$and": [{"year": {"$gte": year_from}}, {"category": {"$eq": "cs.LG"}}]
})
show(f"A: {QUERY_FILTERED!r}, від {year_from} року, cs.LG", result_a)

result_b = search(QUERY_FILTERED, {"year": {"$lt": 2015}})
show(f"B: {QUERY_FILTERED!r}, до 2015 року, будь-яка категорія", result_b)

for name, result in (("A", result_a), ("B", result_b)):
    if result:
        scores = [m.score for m in result]
        categories = sorted({m.metadata["category"] for m in result})
        print(f"{name}: середня схожість {np.mean(scores):.4f}, "
              f"категорії: {', '.join(categories)}")

# 5. Порівняння метрик на локальних ембеддингах
q = encode_query(QUERY_SEMANTIC)
dot = embeddings @ q
cosine = dot / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q))
l2 = np.linalg.norm(embeddings - q, axis=1)

# Для cosine і dot більше значення краще, для L2 краще менше
top = {
    "cosine similarity": (np.argsort(-cosine)[:TOP_K], cosine),
    "dot product":       (np.argsort(-dot)[:TOP_K], dot),
    "L2-distance":       (np.argsort(l2)[:TOP_K], l2),
}

print(f"\n{'=' * 80}\nПорівняння метрик: {QUERY_SEMANTIC!r}\n{'=' * 80}")
for name, (ids, values) in top.items():
    print(f"\n{name}:")
    for rank, i in enumerate(ids, 1):
        print(f"  {rank}. [{values[i]:.4f}] paper_{i}: {df['title'].iloc[i][:80]}")

ids_cos, ids_dot, ids_l2 = (list(ids) for ids, _ in top.values())
norms = np.linalg.norm(embeddings, axis=1)
print(f"\nНорми ембеддингів: від {norms.min():.6f} до {norms.max():.6f}")
print(f"Топ-{TOP_K} cosine і dot product однакові: {ids_cos == ids_dot}")
print(f"Топ-{TOP_K} cosine і L2 однакові: {ids_cos == ids_l2}")
print(f"Макс. відхилення від L2^2 = 2 - 2*cos: {np.abs(l2**2 - (2 - 2 * cosine)).max():.1e}")

common = {m.id for m in semantic} & {f"paper_{i}" for i in ids_cos}
print(f"Збіг топ-{TOP_K} Pinecone і локального пошуку: {len(common)} з {TOP_K}")