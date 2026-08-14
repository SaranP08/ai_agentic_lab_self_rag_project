# Self-RAG (Self-Reflective Retrieval-Augmented Generation)

A complete, from-scratch Python implementation of **Self-RAG** based on the foundational research paper:
> **Asai et al., 2024** — [*Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*](https://arxiv.org/abs/2310.11511) (ICLR 2024).

This system replaces rigid, static one-shot RAG pipelines with an **explicit model-driven agentic loop** that adaptively decides when to retrieve, self-evaluates document relevance (`[ISREL]`), retries with expanded search pools upon failure, and critiques candidate answer grounding (`[ISSUP]`).

---

## 📑 Table of Contents
1. [Executive Summary & Problem Statement](#-executive-summary--problem-statement)
2. [End-to-End System Architecture](#-end-to-end-system-architecture)
3. [Core Modules & Internal Logics](#-core-modules--internal-logics)
   - [A. Dense Vector Retrieval & Indexing (`src/retriever.py`)](#a-dense-vector-retrieval--indexing-srcretrieverpy)
   - [B. Strict Reflection Tokens (`src/llm_client.py`)](#b-strict-reflection-tokens-srcllm_clientpy)
   - [C. Explicit Agentic Retrieval Loop (`src/self_rag.py`)](#c-explicit-agentic-retrieval-loop-srcself_ragpy)
   - [D. Personalized Memory & Query Disambiguation (`src/memory.py`)](#d-personalized-memory--query-disambiguation-srcmemorypy)
   - [E. Rate Limit Resilience Engine](#e-rate-limit-resilience-engine)
4. [Empirical Evaluation & Comparative Benchmark](#-empirical-evaluation--comparative-benchmark)
5. [Interactive Streamlit Web Application (`app.py`)](#-interactive-streamlit-web-application-apppy)
6. [Design Scope & Deliberate Simplifications](#-design-scope--deliberate-simplifications)
7. [Installation & Quick Start Guide](#-installation--quick-start-guide)

---

## 📌 Executive Summary & Problem Statement

### The Problem with Standard (Naive) RAG:
* **Indiscriminate Retrieval**: Always retrieves $k$ documents, even for simple arithmetic (`2 + 2`) or general knowledge, cluttering context with irrelevant noise.
* **No Relevance Quality Gate**: Blindly concatenates top-$k$ passages into the prompt without checking if they actually answer the query.
* **Hallucinations & Ungrounded Outputs**: Cannot verify whether generated claims are actually supported by reference documents.
* **Static, Fragile Execution**: Fails completely on out-of-domain or trick queries because it lacks a retry mechanism.

### The Self-RAG Solution:
Self-RAG introduces **Self-Reflection Tokens** and an **Agentic Control Loop**:
1. **Adaptive Retrieval (`[RETRIEVE]`)**: Evaluates whether external knowledge is needed or answers directly.
2. **Document Relevance Filtering (`[ISREL]`)**: Critiques retrieved passages, discarding irrelevant text.
3. **Agentic Retry Loop**: If initial passages are rejected, dynamically expands retrieval scope ($k \to 2k$) and retries.
4. **Support Grounding Critique (`[ISSUP]`)**: Evaluates candidate answers and ranks them (`Fully supported` > `Partially supported` > `No support`).

---

## 🏗️ End-to-End System Architecture

```
                               +-----------------------------+
                               |      User Query Input       |
                               +--------------+--------------+
                                              |
                                              v
                                [0. Mem0 Personal Memory]
                                (Context & Disambiguation)
                                              |
                                              v
                               [1. [RETRIEVE] Decision Token]
                                              |
                            +-----------------+-----------------+
                            |                                   |
                  (should_retrieve = False)           (should_retrieve = True)
                            |                                   |
                            v                                   v
                 [Direct LLM Generation]            +=======================+
                            |                       | AGENTIC RETRIEVAL     |
                            |                       | LOOP (while-loop)     |
                            |                       |-----------------------|
                            |                       | 1. Retrieve top-k     |
                            |                       |    (FAISS Cosine Sim) |
                            |                       | 2. [ISREL] Critique   |
                            |                       |    (Relevant/Irrel)   |
                            |                       | 3. If Irrelevant ->   |
                            |                       |    Expand k & retry   |
                            |                       | 4. Bounded by         |
                            |                       |    MAX_RETRIES = 2    |
                            |                       +===========+===========+
                            |                                   |
                            |                  +----------------+----------------+
                            |                  |                                 |
                            |         (Relevant Found)                  (All Irrelevant)
                            |                  |                                 |
                            |                  v                                 v
                            |     +-------------------------+          [Ungrounded Fallback]
                            |     | Candidate Generation    |                    |
                            |     | (1 answer per passage)  |                    |
                            |     +------------+------------+                    |
                            |                  |                                 |
                            |                  v                                 |
                            |     +-------------------------+                    |
                            |     | [ISSUP] Grounding Check |                    |
                            |     | (Fully / Partially / No)|                    |
                            |     +------------+------------+                    |
                            |                  |                                 |
                            |                  v                                 |
                            |     +-------------------------+                    |
                            |     | Candidate Selection     |                    |
                            |     | (Highest Grounding)     |                    |
                            |     +------------+------------+                    |
                            |                  |                                 |
                            +------------------+---------------------------------+
                                               |
                                               v
                                 +----------------------------+
                                 | Final Grounded Answer      |
                                 | + Complete JSON Trace Log  |
                                 +----------------------------+
```

---

## 🧩 Core Modules & Internal Logics

### A. Dense Vector Retrieval & Indexing ([`src/retriever.py`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/src/retriever.py))

* **Corpus Ingestion**: Extracts text directly from [`solar_system_text.pdf`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/solar_system_text.pdf) into 55 distinct factual passages covering planetary astronomy, solar physics, and deep-space missions.
* **Dense Embedding Computation**: Uses `sentence-transformers/all-MiniLM-L6-v2` to map each passage into a 384-dimensional dense semantic vector space:
  $$\mathbf{v} = \text{Embed}(text) \in \mathbb{R}^{384}$$
* **L2 Vector Normalization**: Every document vector and query vector is normalized to unit length:
  $$\mathbf{v}_{\text{norm}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$
* **Inner-Product as Cosine Similarity**: Because vectors are L2-normalized, computing the Inner Product (IP) directly yields exact Cosine Similarity:
  $$\text{Cosine Similarity}(\mathbf{q}, \mathbf{d}) = \mathbf{q}_{\text{norm}} \cdot \mathbf{d}_{\text{norm}} = \sum_{i=1}^{384} q_i \cdot d_i \in [-1, 1]$$
* **FAISS Index Engine**: Utilizes `faiss.IndexFlatIP(384)` for sub-millisecond similarity search.
* **$k$-Expansion Support**: Features a dedicated `retrieve_retry(retry_k=5)` method to pull broader candidate document sets during relevance rejection retries.

---

### B. Strict Reflection Tokens ([`src/llm_client.py`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/src/llm_client.py))

The LLM is prompted with strict instruction-following templates to act as specialized reflection evaluators:

#### 1. `should_retrieve` (`[RETRIEVE]` Token)
* **Goal**: Determine if external documents are required to answer the query.
* **Logic**:
  * Simple arithmetic (`2 + 2`), greetings, or common logic $\to$ returns `False`.
  * Specific factual, historical, domain, or scientific questions $\to$ returns `True`.
* **Output Format**: Binary `Yes` / `No`.

#### 2. `is_relevant` (`[ISREL]` Token)
* **Goal**: Critique whether a retrieved document passage provides useful evidence for the query.
* **Logic**: Evaluates passage content against the user question. If the document is uninformative or off-topic, it rejects it.
* **Output Format**: Categorical `Relevant` / `Irrelevant`. Safe fallback: `Irrelevant`.

#### 3. `is_supported` (`[ISSUP]` Token)
* **Goal**: Critique whether a candidate answer is factually grounded in its source passage.
* **Evaluation Categories**:
  * `Fully supported`: All claims in the answer are directly verified by the passage text.
  * `Partially supported`: Some claims are verified, but others lack direct evidence in the passage.
  * `No support`: The answer contradicts or has no evidence in the passage text.
* **Output Format**: Strict string label. Safe fallback: `No support`.

---

### C. Explicit Agentic Retrieval Loop ([`src/self_rag.py`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/src/self_rag.py))

Unlike standard RAG pipelines that execute a fixed single-pass retrieval, Self-RAG implements an **explicit `while` loop** whose control flow is driven by the model's own judgments:

```python
# Constants near top of src/self_rag.py
MAX_RETRIES = 2

# Agentic Loop Execution Flow
attempts = 0
relevant_passages = []
retrieval_trace = []

while not relevant_passages and attempts < MAX_RETRIES:
    current_k = k * (attempts + 1)
    passages = retriever.retrieve(search_query, k=current_k)
    evaluations = [
        {
            "id": p["id"],
            "score": p.get("score", 0.0),
            "passage": p,
            "isrel": is_relevant(search_query, p["text"], llm_client)
        }
        for p in passages
    ]
    relevant_passages = [
        e["passage"] for e in evaluations if e["isrel"] == "Relevant"
    ]
    retrieval_trace.append({
        "attempt": attempts + 1,
        "k": current_k,
        "evaluations": evaluations,
        "found_relevant": len(relevant_passages) > 0,
    })
    attempts += 1
```

#### Post-Loop Processing & Grounding:
1. **Ungrounded Fallback**: If `relevant_passages` remains empty after `MAX_RETRIES`, the system logs `execution_path = "Retrieved -> All Irrelevant across retries -> Ungrounded Fallback"` and falls back to ungrounded generation rather than hallucinating from irrelevant documents.
2. **Candidate Answer Generation**: For each surviving relevant passage $p_i$, generates an individual candidate answer $A_i = \text{Generate}(Q, p_i)$.
3. **Candidate Support Ranking**: Computes `is_supported(Q, p_i, A_i)` for each candidate and ranks them by priority score:
   $$\text{Score}(\text{Fully supported}) = 3 > \text{Score}(\text{Partially supported}) = 2 > \text{Score}(\text{No support}) = 1$$
4. **Selection**: The top-ranked candidate answer is returned as the final output.

---

### D. Personalized Memory & Query Disambiguation ([`src/memory.py`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/src/memory.py))

* **Mem0 Platform Integration**: Manages long-term conversational memory, facts, and user preferences keyed by `user_id`.
* **Conversational Context Extraction**: After every interaction, user queries and assistant responses are stored as memories.
* **Contextual Query Disambiguation**: Resolves pronouns and references in follow-up queries before retrieval:
  * *User History*: `"I am studying Jupiter."`
  * *User Follow-up*: `"What are its moons?"`
  * *Disambiguated Query*: `"What are Jupiter's moons?"`

---

### E. Rate Limit Resilience Engine ([`src/llm_client.py`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/src/llm_client.py))

* **Automatic Exponential Backoff**: When Groq API returns HTTP `429 RateLimitError` (30 Requests/Minute limit), [`_call_llm`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/src/llm_client.py#L42-L86) automatically catches the exception, pauses (`2.5s -> 5.0s -> 7.5s`), and retries up to 4 times.
* **Model Failover**: If the primary model (`llama-3.1-8b-instant`) stays saturated, it automatically shifts traffic to `llama-3.3-70b-versatile` without interrupting the application.

---

## 📊 Empirical Evaluation & Comparative Benchmark

The project includes an automated 10-query comparison suite ([`compare_pipelines.py`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/compare_pipelines.py)) comparing **Self-RAG (Agentic Loop)** vs. **Naive Baseline RAG**:

### Summary Results Table:

| ID | Test Question | Category | Self-RAG Decision | Agent Loop Attempts | Self-RAG Answer | Naive Baseline RAG Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1** | *What is 2 + 2?* | Zero-Retrieval | `Zero-Retrieval (Direct)` | 0 attempts | `4` | Forces top-3 retrieval; stuffs random solar passages into prompt. |
| **Q2** | *What is the capital of France?* | General Knowledge | `Retry Triggered` $\to$ Fallback | 2 attempts | `Paris.` | Forces top-3 retrieval; passes irrelevant space documents to prompt. |
| **Q3** | *What process generates energy in the core of the Sun?* | Solar Physics | `Retrieved (Single Attempt)` | 1 attempt | `Nuclear fusion (hydrogen into helium at >15M°C).` | Passes unverified top-3 context. |
| **Q4** | *What planet is the hottest in the Solar System?* | Planetary Science | `Retrieved (Single Attempt)` | 1 attempt | `Venus (mean temp 465°C).` | Passes top-3 context indiscriminately. |
| **Q5** | *What is the largest volcano in the Solar System and which planet is it on?* | Martian Geology | `Retrieved (Single Attempt)` | 1 attempt | `Olympus Mons on Mars.` | Passes top-3 context indiscriminately. |
| **Q6** | *What is the Great Red Spot on Jupiter?* | Jovian Atmosphere | `Retrieved (Single Attempt)` | 1 attempt | `A persistent high-pressure storm.` | Passes top-3 context indiscriminately. |
| **Q7** | *What space suit brand did Margaret Hamilton wear while designing the Saturn V rocket?* | Relevance Rejection (Trick Question) | `Retry Triggered` $\to$ Fallback | 2 attempts (Attempt 1: $k=3 \to$ Attempt 2: $k=6$) | Correctly notes no suit brand exists in records; avoids hallucination. | Passes top-3 context and attempts to answer based on unrelated passages. |
| **Q8** | *Which moon of Saturn has a dense nitrogen atmosphere and liquid methane lakes?* | Saturnian Moons | `Retrieved (Single Attempt)` | 1 attempt | `Titan.` | Passes top-3 context indiscriminately. |
| **Q9** | *Which planet experiences the strongest sustained winds in the Solar System?* | Ice Giants | `Retrieved (Single Attempt)` | 1 attempt | `Neptune (speeds up to 2,100 km/h).` | Passes top-3 context indiscriminately. |
| **Q10** | *What was the first human-made object to enter interstellar space?* | Probes & Deep Space | `Retrieved (Single Attempt)` | 1 attempt | `Voyager 1 (entered in August 2012).` | Passes top-3 context indiscriminately. |

*Detailed machine-readable logs and human-readable Markdown reports are generated at [`comparison_results.json`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/comparison_results.json) and [`comparison_results.md`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/comparison_results.md).*

---

## 💻 Interactive Streamlit Web Application ([`app.py`](file:///d:/COLLEGE/SEM%209/AIauto/CAT/app.py))

The Streamlit interface provides a cosmic-themed interactive workspace to converse with the system and inspect its internal reasoning in real-time:

### Features:
1. **Interactive Chat Interface**: Clean chat history with user/assistant bubbles.
2. **Real-Time Reflection Flow Inspector**: Expandable step-by-step card showing:
   * `[RETRIEVE]` Adaptive decision badge (`Zero-Retrieval (Direct)` vs. `Retrieval Triggered`).
   * Agentic Loop attempt breakdown showing each iteration, $k$ value, cosine similarity scores, and `[ISREL]` badges (`🟢 Relevant` / `🔴 Irrelevant`).
   * Candidate generation and `[ISSUP]` grounding status (`🟢 Fully supported`, `🟡 Partially supported`, `🔴 No support`).
3. **Mem0 Memory Manager Sidebar**: Live viewer for stored user memories with single-click memory clearing and custom user session switching.
4. **One-Click Sample Prompts**: Preloaded buttons for Zero-Retrieval, In-Domain science, and Trick/Relevance Rejection questions.

---

## ⚖️ Design Scope & Deliberate Simplifications

In accordance with readable, from-scratch assessment design:
1. **Segment-Level Beam Search (Paper Section 3.3)**: The paper's token-by-token critique-weighted beam search is simplified to **passage-level candidate generation and support ranking** (`Fully supported` > `Partially supported` > `No support`).
2. **`[ISUSE]` Utility Token**: Merged directly into candidate selection based on support grounding priority.
3. **Framework-Free Core**: The Self-RAG logic, reflection token evaluators, and agentic while loop are written in pure Python without reliance on heavy multi-agent frameworks (e.g. LangChain / CrewAI), ensuring maximum transparency and line-by-line interpretability.

---

## 🚀 Installation & Quick Start Guide

### Prerequisites
* Python 3.10 or higher
* Active [Groq Cloud API Key](https://console.groq.com/)
* *(Optional)* [Mem0 API Key](https://app.mem0.ai/) for persistent memory

### 1. Clone & Install Dependencies
```bash
git clone <repo-url>
cd CAT
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
MEM0_API_KEY=m0-your_optional_mem0_key_here
```

### 3. Run Sanity Check on Dense Retriever
```bash
python test_retriever.py
```

### 4. Run the 10-Question Benchmark Suite
```bash
python compare_pipelines.py
```

### 5. Launch Interactive Web UI
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.
