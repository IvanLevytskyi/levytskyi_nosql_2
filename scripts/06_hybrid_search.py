# scripts/06_hybrid_search.py
import os
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, models

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10    # беремо ширше, щоб RRF міг переранжувати
SHOW_K = 5    # скільки результатів виводимо
RRF_K = 60

# Імен авторів немає ні в назвах, ні в анотаціях, тому без цього поля запит
# за автором не спрацював би. False: індекс лише за назвою й анотацією.
INDEX_AUTHORS = True

QUERIES = [
    ("Точний термін", "BERT fine-tuning"),
    ("Ім'я автора", "Yann LeCun convolutional networks"),
    ("Перефразування", "making computers understand human emotions from text"),
]

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
# Той самий спосіб кодування, що й у 02_embed.py: вектор токена [CLS]
model = SentenceTransformer(modules=[
    models.Transformer(MODEL_NAME, max_seq_length=512),
    models.Pooling(768, pooling_mode="cls"),
])
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

# 1. BM25-індекс
def tokenize(text: str) -> list[str]:
    """Нижній регістр, слова й числа"""
    return re.findall(r"\w+", text.lower())

corpus = df["title"] + " " + df["abstract"]
if INDEX_AUTHORS:
    corpus = corpus + " " + df["authors"]
bm25 = BM25Okapi([tokenize(text) for text in corpus])

# 2. Функції пошуку. Кожна повертає список (номер рядка у df, скор), кращі перші.
def search_bm25(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores, kind="stable")[:top_k]
    # Нульовий скор означає, що жодного слова запиту в статті немає
    return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

def search_vector(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    vector = model.encode(query, normalize_embeddings=True).tolist()
    matches = index.query(vector=vector, top_k=top_k, include_metadata=True).matches
    results = []
    for match in matches:
        row = int(match.id.removeprefix("paper_"))
        if row >= len(df) or df["id"].iloc[row] != match.metadata["arxiv_id"]:
            raise ValueError(
                "Індекс Pinecone не відповідає arxiv_subset.parquet: "
                "перезапустіть 02_embed.py і 03_load_to_pinecone.py."
            )
        results.append((row, float(match.score)))
    return results

# 3. Reciprocal Rank Fusion: score(d) = сума 1 / (k + rank(d)) за всіма списками.
# Враховуються лише місця, тому різні шкали BM25 і cosine не заважають.
def rrf(rankings: list[list[tuple[int, float]]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)

def search_hybrid(
    query: str, top_k: int = SHOW_K, k: int = RRF_K, candidates: int = TOP_K
) -> list[tuple[int, float]]:
    return rrf([search_bm25(query, candidates), search_vector(query, candidates)], k)[:top_k]

# 4. Вивід
def describe(doc: int) -> str:
    row = df.iloc[doc]
    return f"{row['title'][:75]} ({row['category']}, {row['year']}; {row['authors'][:40]})"

def show(name: str, results: list[tuple[int, float]], digits: int) -> None:
    print(f"\n--- {name} ---")
    if not results:
        print("Нічого не знайдено")
    for rank, (doc, score) in enumerate(results, 1):
        print(f"{rank}. [{score:.{digits}f}] {describe(doc)}")

def main() -> None:
    n_lecun = df["authors"].str.contains("LeCun", case=False).sum()
    n_bert = corpus.str.contains(r"\bBERT\b").sum()
    print(f"У вибірці {len(df)} статей; з автором LeCun: {n_lecun}, зі словом BERT: {n_bert}")

    for label, query in QUERIES:
        print(f"\n{'=' * 80}\n{label}: {query!r}\n{'=' * 80}")
        lexical, vector = search_bm25(query), search_vector(query)
        hybrid = rrf([lexical, vector])[:SHOW_K]  # те саме, що search_hybrid(query)

        show("BM25", lexical[:SHOW_K], 2)
        show("Векторний (Pinecone)", vector[:SHOW_K], 4)

        # Для гібридного показуємо, які місця дали такий RRF-скор
        places_l = {doc: r for r, (doc, _) in enumerate(lexical, 1)}
        places_v = {doc: r for r, (doc, _) in enumerate(vector, 1)}
        print(f"\n--- Гібридний (RRF, k={RRF_K}) ---")
        for rank, (doc, score) in enumerate(hybrid, 1):
            print(f"{rank}. [RRF {score:.5f}] {describe(doc)}")
            print(f"   місце в BM25: {places_l.get(doc, '-')}, "
                  f"у векторному: {places_v.get(doc, '-')}")

        top_l = {doc for doc, _ in lexical[:SHOW_K]}
        top_v = {doc for doc, _ in vector[:SHOW_K]}
        new = [doc for doc, _ in hybrid if doc not in top_l | top_v]
        print(f"\nСпільних у топ-{SHOW_K} BM25 і векторного: {len(top_l & top_v)}; "
              f"у топ-{TOP_K}: {len(places_l.keys() & places_v.keys())}")
        print(f"У гібридному топ-{SHOW_K}, але не в топ-{SHOW_K} окремих методів: {len(new)}")
        for doc in new:
            print(f"   {describe(doc)}")

        print("\nВплив k (місця BM25/векторний):")
        for k in (1, 60):
            top = rrf([lexical, vector], k)[:SHOW_K]
            print(f"  k={k:<3}", ", ".join(
                f"paper_{d} ({places_l.get(d, '-')}/{places_v.get(d, '-')})" for d, _ in top
            ))

if __name__ == "__main__":
    main()