"""
Sanity check FAISS Dense Vector Retriever with Solar System dataset.

Runs sample queries against solar_system_text.pdf and prints top-k results with similarity scores.
"""

from src.retriever import FAISSRetriever


def main():
    print("=" * 60)
    print("Sanity Check: FAISS Dense Vector Retriever (from PDF)")
    print("=" * 60)

    pdf_path = "solar_system_text.pdf"
    retriever = FAISSRetriever(pdf_path)
    print(f"Loaded {len(retriever.passages)} passages directly from {pdf_path}.\n")

    sample_queries = [
        "What process generates energy in the core of the Sun?",
        "What is the largest volcano in the Solar System?",
        "What planet is the hottest in the Solar System?"
    ]

    for q in sample_queries:
        print(f"Query: '{q}'")
        results = retriever.retrieve(q, k=3)
        for i, res in enumerate(results, 1):
            print(f"  [{i}] ID: {res['id']} | Score: {res['score']:.4f}")
            print(f"      Text: {res['text']}")
        print("-" * 60)


if __name__ == "__main__":
    main()
