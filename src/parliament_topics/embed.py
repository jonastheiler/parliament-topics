"""Embed every Motion with one model and store the vectors in Postgres.

    python -m parliament_topics.embed embeddinggemma-2
    python -m parliament_topics.embed e5-base
    python -m parliament_topics.embed e5-base --eval-only

Afterwards it checks the vectors against the official policy areas: how often do a
Motion's nearest neighbours share a policy area with it, compared with random Motionen?
"""

import argparse
import time

import numpy as np
import psycopg
import torch
from sentence_transformers import SentenceTransformer

from parliament_topics.data import DATABASE_URL, document, to_pgvector

# Each model has its own instruction prefix: both were trained with one, and clustering
# compares texts of the same kind ("symmetric"), so every text gets the same prefix.
MODELS = {
    "embeddinggemma-2": {
        "name": "google/embeddinggemma-2",
        "prefix": "task: clustering | query: ",
        "dim": 256,  # Matryoshka: the first 256 of 768 numbers keep almost all quality
        # Text only: skip the image and audio encoders (740M -> 270M parameters).
        "config": {"vision_config": None, "audio_config": None},
    },
    "e5-base": {
        "name": "intfloat/multilingual-e5-base",
        "prefix": "query: ",
        "dim": None,  # all 768; e5 was not trained to be cut short
        "config": {},
    },
}

# Saved after every chunk: an interrupted run loses at most one chunk and, started
# again, embeds only the Motionen that still have no vector for this model.
CHUNK = 256
MISSING = """
SELECT id, title, text, reason FROM motions
WHERE text <> ''  -- not published yet: often only the placeholder title "Titel folgt"
  AND id NOT IN (SELECT motion_id FROM embeddings WHERE model = %s)
ORDER BY id
"""
INSERT = "INSERT INTO embeddings (motion_id, model, vector) VALUES (%s, %s, %s::vector)"

# For each Motion, its k nearest neighbours by cosine distance (<=>), or k random ones.
# The share of pairs with at least one policy area in common (&&) measures quality.
AGREEMENT = """
SELECT avg((a.policy_areas && b.policy_areas)::int)
FROM embeddings e
CROSS JOIN LATERAL (
  SELECT o.motion_id FROM embeddings o
  WHERE o.model = e.model AND o.motion_id <> e.motion_id
  ORDER BY {order} LIMIT %(k)s
) n
JOIN motions a ON a.id = e.motion_id
JOIN motions b ON b.id = n.motion_id
WHERE e.model = %(model)s
"""


def load(key: str) -> SentenceTransformer:
    spec = MODELS[key]
    # float32: EmbeddingGemma 2 ships in bfloat16, which is ~3x slower on this CPU,
    # and float16 would return NaN.
    return SentenceTransformer(
        spec["name"], config_kwargs=spec["config"], model_kwargs={"dtype": torch.float32}
    )


def encode(model: SentenceTransformer, key: str, texts: list[str]) -> np.ndarray:
    """Unit-length vectors, with the model's prefix and size. Used for Motionen and queries."""
    spec = MODELS[key]
    return model.encode(
        texts,
        prompt=spec["prefix"],
        truncate_dim=spec["dim"],
        normalize_embeddings=True,  # unit length again after cutting
        batch_size=4,  # long texts in float32: small batches keep memory low
    )


def embed(conn: psycopg.Connection, key: str) -> None:
    rows = conn.execute(MISSING, (key,)).fetchall()
    if not rows:
        print(f"{key}: every Motion already has a vector")
        return

    model = load(key)
    start = time.perf_counter()
    for i in range(0, len(rows), CHUNK):
        chunk = rows[i : i + CHUNK]
        vectors = encode(model, key, [document(t, x, r) for _, t, x, r in chunk])
        data = [(row[0], key, to_pgvector(v)) for row, v in zip(chunk, vectors, strict=True)]
        conn.cursor().executemany(INSERT, data)
        conn.commit()
        minutes = (time.perf_counter() - start) / 60
        done = i + len(chunk)
        print(f"{key}: {done}/{len(rows)} Motionen, {vectors.shape[1]} dims, {minutes:.0f} min")


def agreement(conn: psycopg.Connection, key: str, k: int = 10) -> None:
    params = {"model": key, "k": k}
    near = conn.execute(AGREEMENT.format(order="o.vector <=> e.vector"), params).fetchone()[0]
    rand = conn.execute(AGREEMENT.format(order="random()"), params).fetchone()[0]
    print(f"{key}: share of {k} nearest neighbours with a common policy area")
    print(f"  nearest {near:.3f}, random {rand:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--eval-only", action="store_true", help="skip embedding")
    args = parser.parse_args()
    with psycopg.connect(DATABASE_URL) as conn:
        if not args.eval_only:
            embed(conn, args.model)
        agreement(conn, args.model)


if __name__ == "__main__":
    main()
