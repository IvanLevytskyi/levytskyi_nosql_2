# scripts/05_chunking.py
import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer, models

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
N_PAPERS = 30
CHUNK_WORDS = 100     # розмір фіксованого чанка і максимум для семантичного
OVERLAP_WORDS = 20    # перекриття для fixed-size
BATCH_SIZE = 100
TOP_K = 5
INDEX_NAMES = {"fixed": "arxiv-chunks-fixed", "semantic": "arxiv-chunks-semantic"}

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
# Той самий спосіб кодування, що й у 02_embed.py: вектор токена [CLS]
model = SentenceTransformer(modules=[
    models.Transformer(MODEL_NAME, max_seq_length=512),
    models.Pooling(VECTOR_DIM, pooling_mode="cls"),
])
df = pd.read_parquet("data/arxiv_subset.parquet")

# ---------- Розбиття на чанки ----------
ABBREVIATIONS = re.compile(
    r"(?:\b(?i:e\.g|i\.e|cf|vs|al|figs?|eqs?|refs?|sec|dr|prof|resp|approx)"
    r"|\b[A-Z])\.$"
)

def split_sentences(text: str) -> list[str]:
    """Ділимо після . ! ? , якщо далі не мала літера і це не скорочення (e.g., et al.)."""
    sentences, current = [], []
    words = text.split()
    for i, word in enumerate(words):
        current.append(word)
        is_last = i + 1 == len(words)
        ends = re.search(r"[.!?][\"')\]]*$", word) and not ABBREVIATIONS.search(word)
        if is_last or (ends and not words[i + 1][0].islower()):
            sentences.append(" ".join(current))
            current = []
    return sentences

def fixed_spans(n_words: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Межі чанків (початок, кінець) у словах."""
    if not 0 <= overlap < size:
        raise ValueError("overlap має бути від 0 до size - 1")
    spans, start = [], 0
    while True:
        end = min(start + size, n_words)
        spans.append((start, end))
        if end == n_words:
            return spans
        start += size - overlap

def chunk_fixed(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    return [" ".join(words[a:b]) for a, b in fixed_spans(len(words), size, overlap)]

def chunk_semantic(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """
    Додаємо цілі речення, поки не досягнемо max_words.
    Речення, довше за max_words, стає окремим чанком і не розрізається.
    """
    chunks, current, length = [], [], 0
    for sentence in split_sentences(text):
        n = len(sentence.split())
        if current and length + n > max_words:
            chunks.append(" ".join(current))
            current, length = [], 0
        current.append(sentence)
        length += n
    if current:
        chunks.append(" ".join(current))
    return chunks

# ---------- Статистика для відповідей у README ----------
def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for sentence in split_sentences(text):
        end = start + len(sentence.split())
        spans.append((start, end))
        start = end
    return spans

def overlap_stats(texts: list[str], overlap: int) -> dict:
    chunks = words_total = words_stored = cuts = borders = whole = sentences = 0
    for text in texts:
        n = len(text.split())
        spans = fixed_spans(n, CHUNK_WORDS, overlap)
        sents = sentence_spans(text)
        sentence_ends = {b for _, b in sents}
        chunks += len(spans)
        words_total += n
        words_stored += sum(b - a for a, b in spans)
        borders += len(spans) - 1
        cuts += sum(b not in sentence_ends for _, b in spans[:-1])
        sentences += len(sents)
        whole += sum(any(a <= s and e <= b for a, b in spans) for s, e in sents)
    return {
        "overlap": overlap,
        "чанків": chunks,
        "дубльованих слів, %": round(100 * (words_stored / words_total - 1), 1),
        "меж посеред речення": f"{cuts} з {borders}",
        "речень цілком в одному чанку, %": round(100 * whole / sentences, 1),
    }

# ---------- Pinecone ----------
def get_index(name: str):
    if name not in pc.list_indexes().names():
        print(f"Створюємо індекс {name}...")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(name)

def build_records(papers: pd.DataFrame, kind: str, chunker) -> list[dict]:
    records, texts = [], []
    for row in papers.itertuples(index=False):
        for number, chunk in enumerate(chunker(row.abstract)):
            records.append({
                "id": f"{kind}_{row.id}_{number}",
                "metadata": {
                    "arxiv_id": row.id,
                    "title":    row.title,
                    "text":     chunk,
                    "chunk":    number,
                    "year":     int(row.year),
                    "category": row.category,
                },
            })
            # Назва дає чанку контекст, а формат збігається з тим, на якому вчили модель
            texts.append(f"{row.title} [SEP] {chunk}")
    vectors = model.encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    for record, vector in zip(records, np.round(vectors.astype(np.float64), 6)):
        record["values"] = vector.tolist()
    return records

def upload(index, records: list[dict], kind: str) -> None:
    # Очищаємо індекс від чанків попереднього запуску: після зміни розміру
    # чанка чи overlap частина старих записів інакше залишилася б
    if index.describe_index_stats().total_vector_count > 0:
        index.delete(delete_all=True)
    for start in tqdm(range(0, len(records), BATCH_SIZE), desc=f"Завантаження ({kind})"):
        index.upsert(vectors=records[start:start + BATCH_SIZE])
    # Чекаємо до 60 с, поки статистика оновиться
    for _ in range(30):
        total = index.describe_index_stats().total_vector_count
        if total == len(records):
            break
        time.sleep(2)
    print(f"{INDEX_NAMES[kind]}: {total} векторів (очікували {len(records)})")

def search_chunks(index, query: str, top_k: int = TOP_K) -> list:
    vector = model.encode(query, normalize_embeddings=True).tolist()
    return index.query(vector=vector, top_k=top_k, include_metadata=True).matches

def main() -> None:
    # 1. 30 статей із найдовшими анотаціями (довжину рахуємо в токенах моделі)
    tokenizer = model.tokenizer
    df["tokens"] = [
        len(ids) for ids in tokenizer(df["abstract"].tolist(), verbose=False)["input_ids"]
    ]
    print(f"Анотацій, довших за 512 токенів: {(df['tokens'] > 512).sum()} з {len(df)}")
    papers = df.nlargest(N_PAPERS, "tokens")
    print(f"Вибрано {len(papers)} статей: від {papers['tokens'].min()} "
          f"до {papers['tokens'].max()} токенів")

    # 2. Порівняння стратегій
    texts = papers["abstract"].tolist()
    chunkers = {"fixed": chunk_fixed, "semantic": chunk_semantic}
    for kind, chunker in chunkers.items():
        lengths = [len(c.split()) for t in texts for c in chunker(t)]
        print(f"\n{kind}: {len(lengths)} чанків, слів у чанку: "
              f"від {min(lengths)} до {max(lengths)}, в середньому {np.mean(lengths):.0f}")
        print(f"Приклад ({papers['title'].iloc[0][:70]}):")
        for number, chunk in enumerate(chunker(texts[0])):
            print(f"  [{number}] {chunk[:60]} ... {chunk[-60:]}")

    print(f"\nВплив overlap (fixed-size, {CHUNK_WORDS} слів):")
    stats = pd.DataFrame([overlap_stats(texts, o) for o in (0, 10, 20, 30, 50)])
    print(stats.to_string(index=False))

    # 3-5. Індекси, ембеддинги, завантаження
    indexes = {}
    for kind, chunker in chunkers.items():
        print()
        indexes[kind] = get_index(INDEX_NAMES[kind])
        upload(indexes[kind], build_records(papers, kind, chunker), kind)

    # 6. Пошук. Останній запит узято з анотації, тож правильна відповідь відома
    known = papers.iloc[0]
    sentences = split_sentences(known["abstract"])
    queries = [
        "neural networks for image recognition",
        "observations of galaxies and star formation",
        "quantum many-body systems",
        sentences[len(sentences) // 2],
    ]
    for query in queries:
        print(f"\n{'=' * 80}\nЗапит: {query[:150]}")
        if query == queries[-1]:
            print(f"(речення зі статті arXiv:{known['id']}, очікуємо її на 1-му місці)")
        print("=" * 80)
        for kind, index in indexes.items():
            print(f"\n--- {INDEX_NAMES[kind]} ---")
            for rank, m in enumerate(search_chunks(index, query), 1):
                meta = m.metadata
                print(f"{rank}. [{m.score:.4f}] {meta['title'][:80]} "
                      f"(чанк {int(meta['chunk'])}, {meta['category']}, {int(meta['year'])})")
                print(f"   {meta['text'][:150]}...")

if __name__ == "__main__":
    main()