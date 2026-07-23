"""
Lightweight RAG retriever over the synthetic compliance policy corpus.

Maps to JD requirement:
  - "Ability to integrate cutting-edge AI into [the] workflow. Should be
     comfortable with RAG (Retrieval-Augmented Generation) search... to
     help query massive datasets intuitively" (this exact phrasing is
     from the related GenAI Engineer posting; the Compliance MLE posting's
     "Prior experience with LLMs and Prompt Engineering" desired
     qualification maps to this + llm_explainer.py together)

Uses TF-IDF + cosine similarity rather than a hosted embeddings API so the
whole project runs fully offline/locally with no external API keys —
in production this same interface would swap in a vector DB (e.g. FAISS,
pgvector) with real embedding calls without changing the calling code.
"""

from pathlib import Path
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CORPUS_DIR = Path(__file__).parent.parent / "docs" / "policy_corpus"


@dataclass
class PolicyDoc:
    doc_id: str
    path: Path
    text: str


class PolicyRetriever:
    """Retrieval-augmented lookup over the synthetic policy corpus."""

    def __init__(self, corpus_dir: Path = CORPUS_DIR):
        self.docs = self._load_corpus(corpus_dir)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self.vectorizer.fit_transform([d.text for d in self.docs])

    @staticmethod
    def _load_corpus(corpus_dir: Path):
        docs = []
        for path in sorted(corpus_dir.glob("*.md")):
            text = path.read_text()
            docs.append(PolicyDoc(doc_id=path.stem, path=path, text=text))
        return docs

    def retrieve(self, query: str, top_k: int = 2):
        """Return the top_k most relevant policy docs for a query string."""
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self._matrix)[0]
        ranked = sorted(zip(self.docs, sims), key=lambda x: x[1], reverse=True)
        return [(doc, float(score)) for doc, score in ranked[:top_k]]


def build_query_from_case(case_features: dict) -> str:
    """
    Convert a flagged transaction's feature values into a natural-language
    query for retrieval — e.g. active flags become search terms.
    """
    terms = []
    if case_features.get("near_round_threshold_flag"):
        terms.append("structuring threshold avoidance round amount")
    if case_features.get("sender_high_risk_country") or case_features.get("sender_opacity_flag"):
        terms.append("shell entity opaque ownership high risk jurisdiction incorporation")
    if case_features.get("sender_txn_count_30d", 0) and case_features["sender_txn_count_30d"] > 3:
        terms.append("transaction velocity rolling window layering")
    if not terms:
        terms.append("general transaction risk review")
    return " ".join(terms)


if __name__ == "__main__":
    retriever = PolicyRetriever()
    demo_case = {"near_round_threshold_flag": 1, "sender_opacity_flag": 1}
    query = build_query_from_case(demo_case)
    print(f"Query: {query}\n")
    for doc, score in retriever.retrieve(query):
        print(f"  [{score:.3f}] {doc.doc_id}")
