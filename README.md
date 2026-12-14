# parliament-topics

Find the topics in Swiss Parliament Motionen without labels, name them with a local LLM, and browse them through an API and a small UI. Input data, embeddings, runs and results all live in one Postgres database. Source: Parlamentsdienste der Bundesversammlung, Bern, via its open API (ws.parl.ch), downloaded on 9 December 2026. Data, topic labels and UI are German, like the Motionen; code and docs are English.

Status: done (data, embeddings, topics, labels, API, UI). Not an official publication of the Swiss Parliament.

![The UI with the asylum topic: Motionen per year rise from 8 in 2019 to 75 in 2026](docs/ui.png)

## Run

Needs [uv](https://docs.astral.sh/uv/), Docker and a key for the parliament's API, set as `PARL_API_KEY`.

```sh
docker compose up -d                      # Postgres with pgvector, tables from schema.sql
uv run python -m parliament_topics.data   # ~2 min: all Motionen since 2019
uv run python -m parliament_topics.embed embeddinggemma-2   # ~1h45 on a laptop CPU
uv run python -m parliament_topics.embed e5-base            # ~40 min
uv run python -m parliament_topics.topics --model embeddinggemma-2 --random-state 2   # ~1 min
uv run python -m parliament_topics.label   # ~20 min: names the topics of the active run
uv run uvicorn parliament_topics.api:app    # UI at http://127.0.0.1:8000, API docs at /docs
```

Embedding saves every 256 Motionen: if it stops, run it again and it continues. Each topics call stores one run (parameters, metrics, topics, assignments). The API will serve the run marked active: `UPDATE runs SET is_active = (id = 6)`.

## Results

4,772 Motionen with text, 2019–2026.

**Embeddings.** For each Motion, how many of its 10 nearest neighbours share at least one official policy area with it:

| model | dims | time (laptop CPU) | nearest 10 | random 10 |
|---|---|---|---|---|
| EmbeddingGemma 2 | 256 | 104 min | 0.971 | 0.336 |
| multilingual-e5-base | 768 | 39 min | 0.941 | 0.335 |

Gemma's neighbours miss a shared area half as often (3% vs 6%), with a third of the dimensions. Both numbers are flattered: 528 pairs of Motionen have the same text (resubmitted after being written off, or filed in both councils), and a twin is always the nearest neighbour.

**Topics.** UMAP to 5 dimensions (15 neighbours), HDBSCAN with at least 20 Motionen per topic, three random seeds per model (mean, range):

| model | topics | noise | policy purity | keyword diversity |
|---|---|---|---|---|
| EmbeddingGemma 2 | 53 | 24% (22–26) | 0.905 (0.88–0.92) | 0.90 |
| multilingual-e5-base | 42 | 40% (39–41) | 0.907 (0.89–0.92) | 0.89 |

- *Noise:* share of Motionen in no topic.
- *Policy purity:* in each topic, the share of Motionen tagged with its most common policy area. The same topic sizes filled at random score 0.30.
- *Keyword diversity:* share of distinct words among all topics' top 10.

Both models make equally clean topics, but Gemma places 16 points more Motionen in one. The seed alone moves purity by up to 0.04, so a single run per model would not settle the comparison.

The largest topics of the active run (Gemma, seed 2), with their c-TF-IDF keywords:

| Motionen | keywords |
|---|---|
| 320 | personen, asyl, schutzstatus, sem, flüchtlinge |
| 242 | co2, strom, energien, anlagen, energie |
| 208 | landwirtschaft, lebensmittel, agrarpolitik, produkte, schweizer |
| 206 | kvg, versicherten, prämien, leistungen, krankenversicherung |
| 173 | ki, digitale, daten, digitalen, plattformen |
| 138 | mieter, mieterinnen, mieten, vermieter, rpg |
| 138 | armee, verteidigungsfähigkeit, verteidigung, schweizer, sicherheit |

**Labels.** Qwen3-1.7B (bfloat16, on the CPU) reads each topic's keywords and the titles of the 8 Motionen closest to its centre, and answers in German, like the data, with a description and a label. All 54 answers were valid JSON.

| keywords (c-TF-IDF) | LLM label |
|---|---|
| personen, asyl, schutzstatus | Asyl |
| kvg, versicherten, prämien | Gesundheitsversicherung |
| mieter, mieterinnen, mieten | Mietpreis und Wohnraum |
| ahv, rente, säule | Rentenversorgung |
| wolf, wölfe, arten | Wolfspopulation |
| gotthard, transitverkehr, gewicht | Transitverkehr |
| grenzgängerinnen, grenzgänger, tessin | Grenzgänger |
| landwirtschaft, lebensmittel, agrarpolitik | Agrarpolitik |

The labels are short and sometimes broad ("Sicherheit", "Wirtschaft"), and a few descriptions have grammar slips ("Abgeschaffung"): the limits of a 1.7B model. What made the prompt work:

- **Stay in the data's language.** A first English version called the cross-border commuters from Italy "Migration and Integration" and left 2 of 54 labels German anyway. In German, both come out right.
- **Description first, label second.** The model writes left to right, so the label sums up a sentence it has just written about the whole topic, not one Motion's title.
- **No example label.** An example in the prompt ("Public transport funding") turned up as the label of the pension topic.
- **Ask for neutrality.** Without it, Motionen for transit zones and a cap on asylum requests were described as asking for "a more humane and fair asylum policy". Now: "Transitzonen für Asylverfahren und eine Obergrenze für Asylgesuche".
- **Rules in code, not only in the prompt.** One answer used "ß" despite the request for Swiss spelling, so the code replaces it.
- **Distinct titles.** Identical Motionen otherwise took two of the example slots.

## UI

One static page in German (`ui.html`, no framework or chart library) that calls the API: the topics by size, a topic's description, keywords, Motionen per year and newest Motionen, and a box that finds the topic for your own text. It follows the system's light or dark mode. The screenshot at the top shows it.

## API

| endpoint | returns |
|---|---|
| `GET /topics` | topics of the active run: label, description, keywords, size |
| `GET /topics/{id}/motions` | a topic's newest Motionen, linked to parlament.ch (`-1` = noise) |
| `GET /topics/{id}/trend` | Motionen per year |
| `GET /source` | the data's source and download date |
| `POST /classify` | the three topics whose centre is closest to a new text |

```
POST /classify {"text": "Der Wolf reisst immer mehr Schafe. Die Kantone sollen Wölfe einfacher abschiessen dürfen."}
→ Wolfspopulation 0.86, Tierschutz 0.84, Bundesverwaltung 0.83
```

The first `/classify` loads EmbeddingGemma 2 (~4 s), later calls take ~0.2 s. The similarities sit close together (0.83–0.92) because all Motionen share a common direction in embedding space, and broad topics like the federal budget lie near the middle of all of them. The ranking is what counts, not the number.

## Plan

1. **Data:** Motionen since 2019 into Postgres, with the official policy areas for evaluation.
2. **Embeddings:** EmbeddingGemma 2, cut to 256 dimensions, against multilingual-e5-base as a baseline. Stored once per model and reused by every run.
3. **Topics:** UMAP and HDBSCAN on the embeddings, keywords per topic with c-TF-IDF. Each run stores its parameters, metrics and results.
4. **Labels:** a small local LLM names each topic from its keywords and example motions.
5. **API:** FastAPI over the active run: topics, their motions, and a topic for new text.
6. **UI:** topics, their keywords and how often they come up over time.
7. **No published data set:** the parliament's terms give no open license and require written consent to reproduce its content, so the data stays local. The repo rebuilds it from the API.

## Key ideas

- **The database is the pipeline's memory:** raw input, cached embeddings, run parameters and results sit in one place, linked by keys. Every result can be traced to the run and data that made it.
- **Instruction prefixes:** both embedding models were trained with a task prefix. Clustering compares texts of the same kind, so every Motion gets the same one (`task: clustering | query: ` for Gemma, `query: ` for e5).
- **Matryoshka embeddings:** EmbeddingGemma 2 was trained so the first 256 of its 768 numbers carry almost all the meaning. Cut, then rescale to length 1.
- **Topics without choosing their number:** UMAP keeps each Motion's neighbours close in 5 dimensions, HDBSCAN finds the dense groups and leaves the rest as noise. Only the smallest topic size is set.
- **c-TF-IDF:** each topic's Motionen are glued into one document, and TF-IDF across topics finds the words that set it apart. Words in more than 30% of all Motionen ("der", "Bundesrat", "beauftragt") are dropped instead of using a German stop-word list.
- **An LLM only for naming:** the topics come from embeddings and clustering; the LLM is called once per topic (54 calls), not per Motion, so a small local model is enough.
- **Serving a run, not a model:** the API reads results and centroids from Postgres. Only `/classify` needs a model, to embed the new text; finding its topic is one pgvector query.
- **Free evaluation data:** the parliament tags each Motion with policy areas. Topics found without labels can be checked against them.
