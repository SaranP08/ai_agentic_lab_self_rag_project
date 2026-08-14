"""
High-Density Complete Automotive Dataset Indexing Script.
Extracts technical passages from all pages of all 58 PDF manuals in data/pdfs/,
filters out OCR/diagram noise, and builds a comprehensive FAISS dense index.
"""

import os
import glob
import time
import json
import re
import numpy as np
import faiss
import pypdf
from sentence_transformers import SentenceTransformer

PDF_DIR = "data/pdfs"
CACHE_DIR = "data/cache"
INDEX_FILE = os.path.join(CACHE_DIR, "automotive_faiss.index")
PASSAGES_FILE = os.path.join(CACHE_DIR, "automotive_passages.json")
CORPUS_FILE = "data/corpus.json"

def clean_text(text: str) -> str:
    # Remove non-printable / control chars
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', ' ', text)
    # Remove diagram pointer sequences like (1) (2) (3) (4)
    text = re.sub(r'(\(\d+\)\s*){3,}', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_page_text(cleaned_text: str, max_chunk_len: int = 400) -> list:
    """Split clean page text into coherent informative chunks."""
    if len(cleaned_text) < 60:
        return []
    
    # Split by periods or paragraphs
    sentences = [s.strip() for s in cleaned_text.split('. ') if len(s.strip()) > 20]
    chunks = []
    curr = []
    curr_len = 0

    for s in sentences:
        curr.append(s)
        curr_len += len(s) + 2
        if curr_len >= max_chunk_len:
            block = ". ".join(curr)
            if len(block) >= 80:
                chunks.append(block if block.endswith('.') else block + '.')
            curr = []
            curr_len = 0

    if curr:
        block = ". ".join(curr)
        if len(block) >= 80:
            chunks.append(block if block.endswith('.') else block + '.')

    return chunks

def build_full_automotive_corpus():
    os.makedirs(CACHE_DIR, exist_ok=True)
    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    print(f"Found {len(pdf_files)} PDF manuals in {PDF_DIR}.")

    all_passages = []
    doc_count = 0

    start_time = time.time()
    for pdf_path in pdf_files:
        pdf_name = os.path.basename(pdf_path)
        try:
            reader = pypdf.PdfReader(pdf_path)
            num_pages = len(reader.pages)
            
            for page_idx in range(num_pages):
                try:
                    raw = reader.pages[page_idx].extract_text()
                    if not raw or len(raw.strip()) < 50:
                        continue
                    
                    cleaned = clean_text(raw)
                    # Ignore pure table-of-contents dot lines
                    if cleaned.count('....') > 4 or cleaned.count('····') > 4:
                        continue

                    page_chunks = chunk_page_text(cleaned, max_chunk_len=400)
                    for c in page_chunks:
                        # Ensure chunk has enough alphabetic characters (not just numbers/symbols)
                        alpha_count = sum(1 for ch in c if ch.isalpha())
                        if alpha_count / max(len(c), 1) < 0.6:
                            continue
                        
                        doc_count += 1
                        all_passages.append({
                            "id": f"doc_{doc_count:06d}",
                            "source_pdf": pdf_name,
                            "page": page_idx + 1,
                            "text": f"[{pdf_name} | Page {page_idx+1}] {c}"
                        })
                except Exception:
                    continue
        except Exception as e:
            print(f"Error reading {pdf_name}: {e}")

    print(f"Extracted {len(all_passages)} high-density passages across {len(pdf_files)} PDFs in {time.time()-start_time:.2f}s.")

    # Save passages metadata
    with open(PASSAGES_FILE, "w", encoding="utf-8") as f:
        json.dump(all_passages, f, indent=2, ensure_ascii=False)

    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_passages[:500], f, indent=2, ensure_ascii=False)

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [p["text"] for p in all_passages]

    print(f"Encoding {len(texts)} passages in batches...")
    start_emb = time.time()
    embeddings = model.encode(texts, batch_size=128, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)
    print(f"Embeddings computed in {time.time()-start_emb:.2f}s.")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)
    print(f"FAISS index saved to {INDEX_FILE}. Total passages indexed: {index.ntotal}")

if __name__ == "__main__":
    build_full_automotive_corpus()
