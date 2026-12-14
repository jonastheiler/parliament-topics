"""REST API over the active topic run.

    uv run uvicorn parliament_topics.api:app
    open http://127.0.0.1:8000 (UI) or http://127.0.0.1:8000/docs (API)

Every query reads the run marked active in the runs table, so switching to another run is
one UPDATE in the database, with no restart.
"""

from datetime import date
from functools import cache
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from parliament_topics.data import DATABASE_URL, to_pgvector
from parliament_topics.embed import encode, load

ACTIVE = "(SELECT id FROM runs WHERE is_active)"
CURIA = "https://www.parlament.ch/de/ratsbetrieb/suche-curia-vista/geschaeft?AffairId="
# The parliament's terms ask for exactly this source and a visible download date.
SOURCE = "Parlamentsdienste der Bundesversammlung, Bern"

app = FastAPI(
    title="parliament-topics",
    description="Topics found in Swiss Parliament Motionen since 2019. "
    "Not an official publication of the Swiss Parliament.",
)


class Topic(BaseModel):
    id: int
    label: str | None
    description: str | None
    keywords: list[str]
    motions: int


class Motion(BaseModel):
    id: str
    title: str
    submitted: date
    party: str | None
    url: str


class Year(BaseModel):
    year: int
    motions: int


class Text(BaseModel):
    text: str = Field(
        min_length=20,
        examples=["Der Bundesrat wird beauftragt, Solaranlagen auf Dächern stärker zu fördern."],
    )


class Source(BaseModel):
    source: str
    downloaded: date


class Match(BaseModel):
    topic: int
    label: str | None
    similarity: float


def query(sql: str, params: tuple = ()) -> list[dict]:
    # A short connection per request: simple, and fast enough for a local API.
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        return conn.execute(sql, params).fetchall()


def url(number: str) -> str:
    """Link to the Motion on parlament.ch, whose id is 20 + the number without the dot."""
    return CURIA + "20" + number.replace(".", "")


@cache
def embedder(key: str):
    """Load the embedding model once, on the first /classify call, not at startup."""
    return load(key)


@app.get("/", include_in_schema=False)
def ui():
    """The UI: one static page that calls the endpoints below."""
    return FileResponse(Path(__file__).with_name("ui.html"))


@app.get("/source", response_model=Source)
def source():
    """Where the data comes from and when it was downloaded."""
    downloaded = query("SELECT max(fetched_at)::date AS day FROM motions")[0]["day"]
    return {"source": SOURCE, "downloaded": downloaded}


@app.get("/topics", response_model=list[Topic])
def topics():
    """All topics of the active run, largest first."""
    return query(f"""
        SELECT t.id, t.label, t.description, t.keywords, count(*) AS motions
        FROM topics t
        JOIN motion_topics mt ON mt.run_id = t.run_id AND mt.topic_id = t.id
        WHERE t.run_id = {ACTIVE}
        GROUP BY t.run_id, t.id
        ORDER BY motions DESC
    """)


@app.get("/topics/{topic_id}/motions", response_model=list[Motion])
def motions(topic_id: int, limit: int = Query(20, ge=1, le=200)):
    """The newest Motionen of a topic. Topic -1 holds the noise: Motionen in no topic."""
    rows = query(
        f"""
        SELECT m.id, m.title, m.submitted, m.party
        FROM motion_topics mt JOIN motions m ON m.id = mt.motion_id
        WHERE mt.run_id = {ACTIVE} AND mt.topic_id = %s
        ORDER BY m.submitted DESC, m.id DESC
        LIMIT %s
        """,
        (topic_id, limit),
    )
    if not rows:
        raise HTTPException(404, f"no topic {topic_id} in the active run")
    return [{**row, "url": url(row["id"])} for row in rows]


@app.get("/topics/{topic_id}/trend", response_model=list[Year])
def trend(topic_id: int):
    """Motionen per year in a topic."""
    rows = query(
        f"""
        SELECT extract(year FROM m.submitted)::int AS year, count(*) AS motions
        FROM motion_topics mt JOIN motions m ON m.id = mt.motion_id
        WHERE mt.run_id = {ACTIVE} AND mt.topic_id = %s
        GROUP BY year ORDER BY year
        """,
        (topic_id,),
    )
    if not rows:
        raise HTTPException(404, f"no topic {topic_id} in the active run")
    return rows


@app.post("/classify", response_model=list[Match])
def classify(body: Text):
    """The three topics whose centre is closest to a new text."""
    key = query(f"SELECT params->>'model' AS model FROM runs WHERE id = {ACTIVE}")[0]["model"]
    vector = to_pgvector(encode(embedder(key), key, [body.text])[0])
    return query(
        f"""
        SELECT id AS topic, label, 1 - (centroid <=> %s::vector) AS similarity
        FROM topics WHERE run_id = {ACTIVE}
        ORDER BY centroid <=> %s::vector
        LIMIT 3
        """,
        (vector, vector),
    )
