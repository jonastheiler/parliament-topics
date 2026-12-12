"""Name each topic of a run with a small local LLM.

    python -m parliament_topics.label           # the active run
    python -m parliament_topics.label --run 6

The model sees a topic's c-TF-IDF keywords and the titles of its most typical Motionen,
and answers in German with a one-sentence description and a short label.
"""

import argparse
import json

import psycopg
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from parliament_topics.data import DATABASE_URL

MODEL = "Qwen/Qwen3-1.7B"

# German, like the data: the labels sit next to German keywords and titles, and a small
# model names a topic better in the language it reads than while translating.
SYSTEM = "Du fasst politische Texte sachlich und neutral zusammen, auf Schweizer Hochdeutsch \
(ss statt ß)."

PROMPT = """Stichwörter und typische Titel eines Themas aus Motionen des Schweizer Parlaments:

Stichwörter: {keywords}

Typische Motionen:
{titles}

Beschreibe das Thema als Ganzes, nicht eine einzelne Motion. Sage, was die Motionen verlangen, \
ohne es zu bewerten. Antworte nur mit JSON:
{{"description": "<ein Satz, höchstens 25 Wörter>", "label": "<das Thema in 2 bis 5 Wörtern>"}}"""
# The description comes first on purpose: the model writes left to right, so the label
# sums up a sentence it has just written about the whole topic.

# Typical = closest to the topic's centre in embedding space (<=> is cosine distance).
# Distinct titles: some Motionen were filed twice with the same text.
TYPICAL = """
SELECT m.title FROM motion_topics mt
JOIN motions m ON m.id = mt.motion_id
JOIN embeddings e ON e.motion_id = m.id AND e.model = %(model)s
WHERE mt.run_id = %(run)s AND mt.topic_id = %(topic)s
GROUP BY m.title
ORDER BY min(e.vector <=> %(centroid)s::vector)
LIMIT 8
"""


def prompt(keywords: list[str], titles: list[str]) -> str:
    return PROMPT.format(keywords=", ".join(keywords), titles="\n".join(f"- {t}" for t in titles))


def parse(reply: str) -> dict:
    """The JSON object in the reply; small models sometimes add text around it."""
    return json.loads(reply[reply.index("{") : reply.rindex("}") + 1])


def generate(model, tokenizer, text: str) -> str:
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        add_generation_prompt=True,
        enable_thinking=False,  # Qwen3 would otherwise reason at length before answering
        return_tensors="pt",
        return_dict=True,
    )
    output = model.generate(**inputs, max_new_tokens=150, do_sample=False)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=int, help="default: the active run")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    # bfloat16 halves the memory of float32 (3.4 instead of 6.8 GB).
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)

    with psycopg.connect(DATABASE_URL) as conn:
        run = args.run or conn.execute("SELECT id FROM runs WHERE is_active").fetchone()[0]
        embedding_model = conn.execute(
            "SELECT params->>'model' FROM runs WHERE id = %s", (run,)
        ).fetchone()[0]
        topics = conn.execute(
            "SELECT id, keywords, centroid::text FROM topics WHERE run_id = %s ORDER BY id",
            (run,),
        ).fetchall()
        for topic, keywords, centroid in topics:
            params = {"model": embedding_model, "run": run, "topic": topic, "centroid": centroid}
            titles = [row[0] for row in conn.execute(TYPICAL, params)]
            reply = generate(model, tokenizer, prompt(keywords, titles))
            try:
                answer = parse(reply)
            except ValueError:  # no valid JSON: leave this topic unnamed, go on
                print(f"{topic:>3}  no label, reply was: {reply!r}")
                continue
            # Swiss spelling (the prompt asks for it, but not every answer follows), and
            # capitalized like a heading: "digitale Souveränität" -> "Digitale Souveränität".
            label = answer["label"].replace("ß", "ss")
            label = label[:1].upper() + label[1:]
            description = answer["description"].replace("ß", "ss")
            conn.execute(
                "UPDATE topics SET label = %s, description = %s WHERE run_id = %s AND id = %s",
                (label, description, run, topic),
            )
            conn.commit()  # topic by topic, so a stopped run keeps what it has
            print(f"{topic:>3}  {label}  |  {', '.join(keywords[:4])}", flush=True)


if __name__ == "__main__":
    main()
