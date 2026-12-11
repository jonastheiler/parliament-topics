"""Load Motionen from the parliament's API into Postgres.

    PARL_API_KEY=... python -m parliament_topics.data

Writes one row per Motion into the motions table. Running it again updates rows in place.
"""

import html
import os
import re

import psycopg
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://topics:topics@localhost:5432/topics")

BASE_URL = "https://ws.parl.ch/api/v1/"
PAGE = 1000  # the service returns at most 1000 rows per request
FIELDS = "id,number,submission,title,texts,authors,indexing"
SINCE = "2019-01-01"  # two legislatures: enough for trends, small enough to embed on a CPU

# Retry only errors that may pass on their own (rate limit, server trouble).
RETRY = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
HTTP = requests.Session()
HTTP.mount("https://", HTTPAdapter(max_retries=RETRY))

UPSERT = """
INSERT INTO motions (id, title, submitted, language, party, policy_areas, text, reason)
VALUES (%(id)s, %(title)s, %(submitted)s, %(language)s, %(party)s, %(policy_areas)s,
        %(text)s, %(reason)s)
ON CONFLICT (id) DO UPDATE SET
  title = EXCLUDED.title, submitted = EXCLUDED.submitted, language = EXCLUDED.language,
  party = EXCLUDED.party, policy_areas = EXCLUDED.policy_areas, text = EXCLUDED.text,
  reason = EXCLUDED.reason, fetched_at = now()
"""


def fetch(since: str = SINCE) -> list[dict]:
    """All Motionen submitted since a date, page by page."""
    records = []
    while True:
        params = {
            "q": f'and(eq(type.key,"MOTION"),ge(submission.date,"{since}"))',
            "sort": "id:asc",  # a fixed order, so pages neither overlap nor skip rows
            "page": len(records) // PAGE,
            "size": PAGE,
            "lang": "de",  # texts submitted in French or Italian come translated
            "include": FIELDS,
        }
        headers = {"X-API-KEY": os.environ["PARL_API_KEY"]}
        response = HTTP.get(BASE_URL + "businesses", params=params, headers=headers, timeout=300)
        response.raise_for_status()
        body = response.json()
        records += body["content"]
        if not body["page"]["hasNext"]:
            return records


def clean_html(text: str | None) -> str:
    """HTML snippets to plain text, keeping paragraphs as blank lines."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"</(p|li|div|h\d)>|<br\s*/?>", "\n\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    paragraphs = (re.sub(r"\s+", " ", p).strip() for p in text.split("\n\n"))
    return "\n\n".join(p for p in paragraphs if p)


def party(record: dict) -> str | None:
    """The submitter's party, or None for committees and parliamentary groups."""
    members = (record.get("authors") or {}).get("assemblyMembers") or []
    if not members:
        return None
    name = (members[0].get("party") or {}).get("shortName")
    return name if name not in (None, "-") else None


def to_row(record: dict) -> dict:
    """One API record to one row of the motions table."""
    texts = record.get("texts") or {}
    topics = (record.get("indexing") or {}).get("topics") or []
    return {
        "id": record["number"],
        "title": record["title"],
        "submitted": record["submission"]["date"],
        "language": record["submission"].get("language"),
        "party": party(record),
        "policy_areas": [t["topic"]["name"] for t in topics if t.get("topic")],
        "text": clean_html(texts.get("submittedText")),
        "reason": clean_html(texts.get("statementOfReasons")),
    }


def document(title: str, text: str, reason: str) -> str:
    """The text a Motion is embedded as: title, request and reasons."""
    return "\n\n".join(part for part in (title, text, reason) if part)


def to_pgvector(vector) -> str:
    """pgvector's text format, '[0.1,0.2,...]', so no extra adapter package is needed."""
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


def validate(rows: list[dict]) -> None:
    """Fail loudly instead of silently storing bad data."""
    problems = []
    if len({r["id"] for r in rows}) < len(rows):
        problems.append("duplicate ids")
    if any(not r["title"] for r in rows):
        problems.append("title missing")
    if sum(not r["text"] for r in rows) > 0.01 * len(rows):
        problems.append("more than 1% without text")
    if problems:
        raise ValueError("; ".join(problems))


def main() -> None:
    # The service can return the same business twice: keep one row per number.
    rows = list({r["id"]: r for r in map(to_row, fetch())}.values())
    validate(rows)
    with psycopg.connect(DATABASE_URL) as conn:
        conn.cursor().executemany(UPSERT, rows)
    print(f"{len(rows)} Motionen since {SINCE} loaded")


if __name__ == "__main__":
    main()
