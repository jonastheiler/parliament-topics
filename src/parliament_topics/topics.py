"""Find topics in the embedded Motionen and store them as one run.

    python -m parliament_topics.topics --model embeddinggemma-2 --min-cluster-size 20
    python -m parliament_topics.topics --model embeddinggemma-2 --activate

UMAP squeezes the vectors to a few dimensions, HDBSCAN finds dense groups in them (the
rest is noise, topic -1), and c-TF-IDF picks the words that set each group apart.
"""

import argparse
import json
from collections import Counter

import numpy as np
import psycopg
from psycopg.types.json import Jsonb
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from parliament_topics.data import DATABASE_URL, document, to_pgvector

LOAD = """
SELECT m.id, m.title, m.text, m.reason, m.policy_areas, e.vector::text
FROM motions m JOIN embeddings e ON e.motion_id = m.id
WHERE e.model = %s ORDER BY m.id
"""


def reduce(vectors: np.ndarray, params: dict) -> np.ndarray:
    """UMAP: few dimensions that keep each Motion's nearest neighbours close."""
    umap = UMAP(
        n_neighbors=params["n_neighbors"],
        n_components=params["n_components"],
        min_dist=0.0,  # let groups pack tightly: good for clustering, not for plotting
        metric="cosine",
        random_state=params["random_state"],  # UMAP is random: fix it to repeat a run
    )
    return umap.fit_transform(vectors)


def cluster(points: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """HDBSCAN: topic per Motion (-1 = noise) and how firmly it belongs to it."""
    hdbscan = HDBSCAN(min_cluster_size=params["min_cluster_size"])
    labels = hdbscan.fit_predict(points)
    return labels, hdbscan.probabilities_


def keywords(texts: list[str], labels: np.ndarray, top_n: int = 10) -> dict[int, list[str]]:
    """c-TF-IDF: per topic, the words that are frequent in it and rare in the others."""
    # Words in more than 30% of all Motionen ("der", "Bundesrat", "beauftragt") say nothing
    # about a topic: dropping them replaces a hand-written German stop-word list.
    vectorizer = CountVectorizer(max_df=0.3, min_df=5)
    counts = vectorizer.fit_transform(texts)  # Motionen x words
    topic_ids = sorted(set(labels.tolist()) - {-1})
    # Glue each topic's Motionen into one document: topics x words.
    per_topic = np.vstack([np.asarray(counts[labels == t].sum(axis=0)) for t in topic_ids])
    tf = per_topic / per_topic.sum(axis=1, keepdims=True)  # share, so big topics don't win
    # max(.., 1): words seen only in noise Motionen have no count in any topic.
    idf = np.log(1 + per_topic.sum(axis=1).mean() / np.maximum(per_topic.sum(axis=0), 1))
    words = vectorizer.get_feature_names_out()
    return {
        t: [str(words[i]) for i in row.argsort()[::-1][:top_n]]
        for t, row in zip(topic_ids, tf * idf, strict=True)
    }


def centroids(vectors: np.ndarray, labels: np.ndarray) -> dict[int, np.ndarray]:
    """Mean vector per topic, in the original embedding space: new texts join the nearest."""
    result = {}
    for t in sorted(set(labels.tolist()) - {-1}):
        mean = vectors[labels == t].mean(axis=0)
        result[t] = mean / np.linalg.norm(mean)
    return result


def evaluate(labels: np.ndarray, areas: list[list[str]], words: dict) -> dict:
    """Quality without labels of our own, plus agreement with the official policy areas."""
    in_topic = labels >= 0
    # Purity: in each topic, the share of Motionen tagged with its most common policy area.
    hits = 0
    for t in words:
        members = [areas[i] for i in np.flatnonzero(labels == t)]
        top_area = Counter(a for m in members for a in m).most_common(1)[0][0]
        hits += sum(top_area in m for m in members)
    top_words = [w for ws in words.values() for w in ws]
    return {
        "topics": len(words),
        "noise": round(1 - float(in_topic.mean()), 3),
        "policy_purity": round(hits / int(in_topic.sum()), 3),
        # Share of distinct words among all topics' top words: low = topics repeat each other.
        "keyword_diversity": round(len(set(top_words)) / len(top_words), 3),
    }


def save(conn, params, metrics, ids, labels, probabilities, words, centres, activate) -> int:
    """One run with its topics and assignments, in one transaction."""
    run_id = conn.execute(
        "INSERT INTO runs (params, metrics) VALUES (%s, %s) RETURNING id",
        (Jsonb(params), Jsonb(metrics)),
    ).fetchone()[0]
    conn.cursor().executemany(
        "INSERT INTO topics (run_id, id, keywords, centroid) VALUES (%s, %s, %s, %s::vector)",
        [(run_id, t, words[t], to_pgvector(centres[t])) for t in words],
    )
    conn.cursor().executemany(
        "INSERT INTO motion_topics (run_id, motion_id, topic_id, probability)"
        " VALUES (%s, %s, %s, %s)",
        [
            (run_id, motion_id, int(t), float(p))
            for motion_id, t, p in zip(ids, labels, probabilities, strict=True)
        ],
    )
    if activate:  # the API serves exactly one run
        conn.execute("UPDATE runs SET is_active = (id = %s)", (run_id,))
    conn.commit()
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="embeddinggemma-2")
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--n-components", type=int, default=5)
    parser.add_argument("--min-cluster-size", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--activate", action="store_true", help="make the API serve this run")
    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "activate"}

    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(LOAD, (args.model,)).fetchall()
        if not rows:
            raise SystemExit(f"no embeddings for {args.model}: run parliament_topics.embed first")
        ids = [r[0] for r in rows]
        texts = [document(title, text, reason) for _, title, text, reason, _, _ in rows]
        areas = [r[4] for r in rows]
        vectors = np.array([json.loads(r[5]) for r in rows])  # '[0.1,...]' is valid JSON

        labels, probabilities = cluster(reduce(vectors, params), params)
        words = keywords(texts, labels)
        metrics = evaluate(labels, areas, words)
        run_id = save(
            conn,
            params,
            metrics,
            ids,
            labels,
            probabilities,
            words,
            centroids(vectors, labels),
            args.activate,
        )

    print(f"run {run_id}: {metrics}")
    sizes = Counter(labels[labels >= 0].tolist())
    for t, size in sizes.most_common():
        print(f"  {t:>3} {size:>4}  {', '.join(words[t][:6])}")


if __name__ == "__main__":
    main()
