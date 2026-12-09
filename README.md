# parliament-topics

Find the topics in Swiss Parliament Motionen without labels, name them with a local LLM, and browse them through an API and a small UI. Input data, embeddings, runs and results all live in one Postgres database. The texts come from the parliament's open API (ws.parl.ch).

Status: M1 done (data in Postgres). Not an official publication of the Swiss Parliament.

## Run

Needs [uv](https://docs.astral.sh/uv/), Docker and a key for the parliament's API, set as `PARL_API_KEY`.

```sh
docker compose up -d                      # Postgres with pgvector, tables from schema.sql
uv run python -m parliament_topics.data   # ~1 min: all Motionen since 2019
```

## Plan

1. **Data:** Motionen since 2019 into Postgres, with the official policy areas for evaluation.
2. **Embeddings:** EmbeddingGemma 2, cut to 256 dimensions, against multilingual-e5 as a baseline. Stored once per model and reused by every run.
3. **Topics:** UMAP and HDBSCAN on the embeddings, keywords per topic with c-TF-IDF. Each run stores its parameters, metrics and results.
4. **Labels:** a small local LLM names each topic from its keywords and example motions.
5. **API:** FastAPI over the active run: topics, their motions, and a topic for new text.
6. **UI:** topics, their keywords and how often they come up over time.

## Key ideas

- **The database is the pipeline's memory:** raw input, cached embeddings, run parameters and results sit in one place, linked by keys. Every result can be traced to the run and data that made it.
- **Free evaluation data:** the parliament tags each Motion with policy areas. Topics found without labels can be checked against them.
