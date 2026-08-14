"""
FAISS Dense Vector Retriever for Self-RAG.

Ingests knowledge directly from PDF files (default: solar_system_text.pdf),
extracts text passages, encodes them into dense embeddings using SentenceTransformers,
and indexes them with FAISS (Facebook AI Similarity Search) using normalized cosine similarity.
Includes a retry mechanism (k-expansion) when initial top-k passages are rejected.
"""

import os
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
import pypdf
from sentence_transformers import SentenceTransformer


class FAISSRetriever:
    """
    FAISS-based dense document retriever computing Cosine Similarity over text passages.
    Ingests text directly from a PDF file (e.g. solar_system_text.pdf).
    """

    def __init__(
        self,
        pdf_path: str = "solar_system_text.pdf",
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize FAISS index and embedding model directly from a PDF file.

        :param pdf_path: Path to the PDF file (e.g., solar_system_text.pdf).
        :param model_name: SentenceTransformer model name for dense embeddings.
        """
        self.pdf_path = pdf_path
        self.model_name = model_name

        # Load embedding model
        self.model = SentenceTransformer(model_name)

        # Extract passages directly from PDF
        self.passages: List[Dict[str, str]] = self._load_passages_from_pdf(pdf_path)
        self.texts = [p["text"] for p in self.passages]

        # Compute embeddings & build FAISS index
        self.index = self._build_faiss_index()

    def _load_passages_from_pdf(self, pdf_path: str) -> List[Dict[str, str]]:
        """
        Read and parse text passages directly from the given PDF file.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF dataset not found at path: {pdf_path}")

        reader = pypdf.PdfReader(pdf_path)
        raw_text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                raw_text += page_text + "\n"

        # Split and group into clean paragraph passages
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        passages = []
        curr = []
        for line in lines:
            if line == "Solar System Information":
                continue
            curr.append(line)
            if line.endswith(".") or line.endswith(")") or line.endswith('"'):
                passages.append(" ".join(curr))
                curr = []
        if curr:
            passages.append(" ".join(curr))

        # Build document records with IDs
        documents = []
        for idx, text in enumerate(passages):
            documents.append({
                "id": f"doc_{idx + 1:03d}",
                "text": text
            })
        return documents

    def _build_faiss_index(self) -> faiss.IndexFlatIP:
        """
        Encode all passages and construct an Inner-Product (Cosine) FAISS index.
        """
        if not self.texts:
            return faiss.IndexFlatIP(384)

        embeddings = self.model.encode(self.texts, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype(np.float32)

        # L2 normalize vectors so Inner Product equals Cosine Similarity
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        return index

    def retrieve(self, query: str, k: int = 3, **kwargs) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant passages using FAISS dense vector search.

        :param query: Input search question/query string.
        :param k: Number of top passages to return.
        :return: List of dicts with id, text, and similarity score.
        """
        if not query or not query.strip() or len(self.passages) == 0:
            return []

        # Encode and normalize query vector
        query_vector = self.model.encode([query], convert_to_numpy=True)
        query_vector = query_vector.astype(np.float32)
        faiss.normalize_L2(query_vector)

        # Search top-k
        actual_k = min(k, len(self.passages))
        scores, indices = self.index.search(query_vector, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.passages):
                results.append({
                    "id": self.passages[idx]["id"],
                    "text": self.passages[idx]["text"],
                    "score": float(score)
                })
        return results

    def retrieve_retry(self, query: str, retry_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        Retry retrieval by expanding k (from k=3 to k=5) to fetch additional candidate passages
        when initial top-k passages are marked Irrelevant by ISREL.
        """
        return self.retrieve(query, k=retry_k)


# Alias for backward compatibility
TFIDFRetriever = FAISSRetriever
