"""BGE-M3 dense embeddings on the local GPU. Usage: python -m nbarag.rag.embed

Embeds every chunk that has no vector yet, then builds the HNSW index. The model lives in
data/hf (HF_HOME is set in config, so nothing is stored on another drive).
"""

import logging
import time

import numpy as np

from .. import config  # noqa: F401 - sets HF_HOME before transformers is imported
from ..db import connect

log = logging.getLogger("embed")
MODEL = "BAAI/bge-m3"
MAX_TOKENS = 512  # chunks are ~300 tokens; the header and a margin fit inside 512
BATCH = 16  # other programs often hold ~4 GB of the 8 GB card; overflow is 10x slower
WRITE_EVERY = 1_024


class Embedder:
    def __init__(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(MODEL, device=device,
                                         model_kwargs={"torch_dtype": torch.float16}
                                         if device == "cuda" else {})
        self.model.max_seq_length = MAX_TOKENS

    def docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=BATCH, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def query(self, text: str) -> list[float]:
        # BGE-M3 needs no query instruction, unlike older BGE models.
        return self.docs([text])[0].astype(float).tolist()


def gpu_gb() -> float:
    import torch

    return torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0


def self_clean() -> None:
    """Return cached GPU memory so long runs do not creep into slow shared memory."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def chunk_text(context: str, text: str) -> str:
    return f"{context}\n{text}"


def main(limit: int | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    emb = Embedder()
    with connect() as conn:
        todo = conn.execute("SELECT chunk_id, context, text FROM chunks WHERE embedding IS NULL "
                            "ORDER BY length(text)").fetchall()[:limit]  # similar lengths batch faster
        log.info("%d chunks to embed", len(todo))
        t = time.time()
        for i in range(0, len(todo), WRITE_EVERY):
            part = todo[i:i + WRITE_EVERY]
            vecs = emb.docs([chunk_text(c, x) for _, c, x in part])
            with conn.cursor() as cur:
                cur.executemany("UPDATE chunks SET embedding = %s::vector WHERE chunk_id = %s",
                                [(str(v.astype(float).round(6).tolist()), cid)
                                 for v, (cid, _, _) in zip(vecs, part, strict=True)])
            conn.commit()
            self_clean()
            done = i + len(part)
            log.info("%d/%d, %.0f chunks/s, GPU %.1f GB", done, len(todo), done / (time.time() - t),
                     gpu_gb())
        if limit:
            return
        conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks "
                     "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
        conn.commit()
        log.info("index ready")


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
