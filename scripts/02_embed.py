# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, models

INPUT_FILE  = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME  = "allenai/specter2_base"
BATCH_SIZE  = 64
MAX_LENGTH  = 512  # максимальна довжина входу моделі в токенах

def load_model(name: str) -> SentenceTransformer:
    """
    У репозиторії specter2_base немає конфігурації sentence-transformers, тому
    SentenceTransformer(name) мовчки взяв би усереднення токенів (mean pooling).
    Картка моделі бере ембеддинг першого токена [CLS], тож задаємо це явно.
    """
    transformer = models.Transformer(name, max_seq_length=MAX_LENGTH)
    pooling = models.Pooling(768, pooling_mode="cls")
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Пристрій: {device}")
    return SentenceTransformer(modules=[transformer, pooling], device=device)


def main() -> None:
    # 1. Завантажуємо датасет
    df = pd.read_parquet(INPUT_FILE)

    # 2. Формат входу: title [SEP] abstract
    texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

    # 3-4. Кодуємо батчами, з прогресом і нормалізацією до одиничної довжини
    model = load_model(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # 5. Перевірка результату
    print(f"Оброблено текстів: {len(embeddings)}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")

    # 6-7. Створюємо директорію за потреби і зберігаємо
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"Збережено в {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
