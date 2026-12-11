import numpy as np

from parliament_topics.topics import centroids, evaluate, keywords

# Four topics of five Motionen each. Every Motion also says "bundesrat beauftragt".
TOPIC_WORDS = [["strom", "netz"], ["spital", "pflege"], ["bahn", "strasse"], ["armee", "kampfjet"]]
TEXTS = [" ".join([*words, "bundesrat beauftragt"]) for words in TOPIC_WORDS for _ in range(5)]
LABELS = np.repeat([0, 1, 2, 3], 5)


def test_keywords_find_topic_words_and_drop_common_ones():
    words = keywords(TEXTS, LABELS, top_n=2)
    assert [sorted(w) for w in words.values()] == [sorted(w) for w in TOPIC_WORDS]


def test_keywords_ignore_noise():
    labels = LABELS.copy()
    labels[-5:] = -1  # the last topic becomes noise
    assert list(keywords(TEXTS, labels)) == [0, 1, 2]


def test_centroids_have_unit_length():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    centres = centroids(vectors, np.array([0, 0, -1]))
    assert list(centres) == [0]
    assert np.isclose(np.linalg.norm(centres[0]), 1.0)


def test_evaluate():
    labels = np.array([0, 0, 1, 1, -1])
    areas = [["Energie"], ["Energie"], ["Gesundheit"], ["Verkehr"], ["Energie"]]
    words = {0: ["strom", "netz"], 1: ["spital", "netz"]}
    metrics = evaluate(labels, areas, words)
    assert metrics == {"topics": 2, "noise": 0.2, "policy_purity": 0.75, "keyword_diversity": 0.75}
