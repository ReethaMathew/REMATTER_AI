"""RAG (Retrieval-Augmented Generation) module for ReMatter AI.

Loads structured material documents from `knowledge_base.txt`, converts them
into TF-IDF vectors using Scikit-learn, and retrieves the top-k most relevant
documents using cosine similarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MaterialRAG:
    """TF-IDF + cosine similarity retriever over `knowledge_base.txt`."""

    def __init__(
        self,
        kb_path: Union[str, Path] = "knowledge_base.txt",
        min_score: float = 0.05,
    ) -> None:
        """Initialize the retriever, load documents, and build the TF-IDF index.

        Args:
            kb_path: Path to the local knowledge base text file.
            min_score: Minimum cosine similarity required to consider a document
                relevant. Queries scoring below this threshold return no matches.
        """
        self.kb_path = Path(kb_path)
        self.min_score = min_score
        self.documents: List[Dict[str, str]] = []
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )
        self.tfidf_matrix = None

        self.load_documents()
        self._build_index()

    def load_documents(self) -> List[Dict[str, str]]:
        """Read `knowledge_base.txt` and split it into separate document dicts.

        Each block separated by `---` becomes one document with:
        - `title`: Extracted from the `Title:` line (fallback to `Document N`).
        - `category`: Extracted from the `Category:` line if present.
        - `content`: Full text of the document block.
        """
        if not self.kb_path.exists():
            raise FileNotFoundError(f"Knowledge base file not found: {self.kb_path}")

        raw_text = self.kb_path.read_text(encoding="utf-8")
        blocks = [block.strip() for block in raw_text.split("\n---") if block.strip()]

        documents: List[Dict[str, str]] = []
        for idx, block in enumerate(blocks, start=1):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            # Skip pure comment-only blocks if any exist
            non_comment_lines = [line for line in lines if not line.startswith("#")]
            if not non_comment_lines:
                continue

            clean_block = "\n".join(non_comment_lines)
            title = f"Material Document {idx}"
            category = "General"

            for line in non_comment_lines:
                if line.lower().startswith("title:"):
                    title = line.split(":", 1)[1].strip()
                elif line.lower().startswith("category:"):
                    category = line.split(":", 1)[1].strip()

            documents.append(
                {
                    "id": f"doc_{len(documents) + 1}",
                    "title": title,
                    "category": category,
                    "content": clean_block,
                }
            )

        self.documents = documents
        return self.documents

    def _build_index(self) -> None:
        """Fit the TF-IDF vectorizer on all loaded documents."""
        if not self.documents:
            raise ValueError("Knowledge base is empty; cannot build TF-IDF index.")

        corpus = [f"{doc['title']}\n{doc['content']}" for doc in self.documents]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-k most relevant documents for a user query.

        Args:
            query: User input describing an object, material, or question.
            top_k: Maximum number of documents to return (defaults to 3).
            min_score: Optional override for the similarity threshold.

        Returns:
            List of dicts with keys `title`, `category`, `content`, and `score`.
            Returns an empty list if the query is empty or no document passes
            the relevance threshold.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query or self.tfidf_matrix is None or not self.documents:
            return []

        threshold = self.min_score if min_score is None else min_score
        query_vector = self.vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        # Sort indices from highest similarity score to lowest
        ranked_indices = similarities.argsort()[::-1]

        results: List[Dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            score = float(similarities[idx])
            if score < threshold:
                continue
            doc = self.documents[idx]
            results.append(
                {
                    "title": doc["title"],
                    "category": doc["category"],
                    "content": doc["content"],
                    "score": round(score, 4),
                }
            )

        return results

    def retrieve_context(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Return a structured RAG payload ready for `agent.py` and `app.py`.

        Handles the no-match case gracefully by setting `found=False` and
        returning an explanatory message.
        """
        results = self.retrieve(query=query, top_k=top_k)

        if not results:
            return {
                "found": False,
                "titles": [],
                "documents": [],
                "context": "",
                "message": (
                    "No relevant material guidance was found in the local knowledge base. "
                    "Please clarify the material type or ask general safety/recycling guidance."
                ),
            }

        titles = [item["title"] for item in results]
        formatted_chunks = [
            f"[Source: {item['title']} | Relevance: {item['score']:.3f}]\n{item['content']}"
            for item in results
        ]

        return {
            "found": True,
            "titles": titles,
            "documents": results,
            "context": "\n\n---\n\n".join(formatted_chunks),
            "message": f"Retrieved {len(results)} relevant document(s).",
        }


if __name__ == "__main__":
    # Quick standalone verification with sample queries
    rag = MaterialRAG(kb_path=Path(__file__).parent / "knowledge_base.txt")
    print(f"Loaded {len(rag.documents)} documents from knowledge_base.txt.\n")

    sample_queries = [
        "My smartphone battery is swollen and getting hot",
        "Can I recycle a greasy pizza box?",
        "I broke a glass jar on the kitchen floor",
        "Old pressure-treated wooden deck boards",
        "Old bicycle rubber inner tube and worn cotton t-shirts",
        "Leftover paint thinner and fluorescent light bulbs",
        "What is the capital of France?",
    ]

    for q in sample_queries:
        print(f"Query: {q}")
        payload = rag.retrieve_context(q, top_k=3)
        if not payload["found"]:
            print(f"  -> NO MATCH: {payload['message']}\n")
        else:
            for item in payload["documents"]:
                print(f"  -> [{item['score']:.4f}] {item['title']}")
            print()
