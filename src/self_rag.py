"""
Self-RAG (Self-Reflective Retrieval-Augmented Generation) Pipeline Implementation.
Paper: Asai et al., 2024 ("Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection", ICLR 2024).

================================================================================
AGENTIC LOOP CONTROL FLOW:
The retrieval-retry mechanism is designed as an explicit agent loop (while-loop)
where the model's own self-reflective relevance critique ([ISREL]) dynamically
decides the control flow:
  1. Retrieves top-k candidate passages.
  2. Evaluates passage relevance with [ISREL].
  3. If relevant passages are found -> terminates retrieval loop and proceeds to answer generation.
  4. If ALL passages are marked Irrelevant and attempts < MAX_RETRIES -> dynamically expands k and retries.
  5. If still no passages are relevant after MAX_RETRIES -> gracefully falls back to ungrounded generation.

This control flow is determined by the model's own judgments rather than a fixed, static pipeline.
================================================================================
"""

from typing import Dict, Any, List, Optional
from src.retriever import TFIDFRetriever
from src.llm_client import GroqSelfRAGClient

# Maximum retry attempts for the agentic retrieval loop (safety bound)
MAX_RETRIES = 2


def should_retrieve(question: str, llm_client: GroqSelfRAGClient) -> bool:
    """
    Self-RAG Retrieve reflection token.
    Corresponds to Algorithm 1: Line 2 (Decision on whether to retrieve).
    """
    return llm_client.should_retrieve(question)


def is_relevant(question: str, passage: str, llm_client: GroqSelfRAGClient) -> str:
    """
    Self-RAG ISREL reflection token.
    Corresponds to Algorithm 1: Line 5 (Critique passage relevance).
    """
    return llm_client.is_relevant(question, passage)


def is_supported(question: str, passage: str, answer: str, llm_client: GroqSelfRAGClient) -> str:
    """
    Self-RAG ISSUP reflection token.
    Corresponds to Algorithm 1: Line 8 (Critique answer grounding in passage).
    """
    return llm_client.is_supported(question, passage, answer)


def generate_answer(
    question: str,
    passage: Optional[str],
    llm_client: GroqSelfRAGClient,
    memory_context: Optional[str] = None
) -> str:
    """
    Generate candidate answer conditioned on a single passage (or no passage if direct)
    and optional user memory context.
    Corresponds to Algorithm 1: Line 7 (Segment/Answer generation).
    """
    return llm_client.generate_answer(question, passage, memory_context=memory_context)


def self_rag_pipeline(
    question: str,
    retriever: TFIDFRetriever,
    llm_client: GroqSelfRAGClient,
    memory_manager: Optional[Any] = None,
    user_id: str = "default_user",
    k: int = 3
) -> Dict[str, Any]:
    """
    Executes Algorithm 1 from Self-RAG paper (Asai et al., 2024),
    structured around an explicit agentic retrieval-reflection loop,
    enhanced with Mem0 personalized memory retrieval and contextual query disambiguation.

    :param question: User query string.
    :param retriever: TFIDFRetriever/FAISSRetriever instance.
    :param llm_client: GroqSelfRAGClient instance.
    :param memory_manager: Optional Mem0Manager instance for persistent memory.
    :param user_id: User identifier for personalized memory isolation.
    :param k: Initial number of top documents to retrieve per attempt.
    :return: Dict containing final 'answer' and detailed execution 'trace'.
    """
    trace: Dict[str, Any] = {
        "question": question,
        "disambiguated_query": None,
        "relevant_memories": [],
        "should_retrieve": None,
        "retrieval_trace": [],
        "retry_triggered": False,
        "retrieved_passages": [],
        "relevance_evaluations": [],
        "candidates": [],
        "selected_candidate_idx": None,
        "execution_path": ""
    }

    # Step 0: Mem0 Memory Search & Context Retrieval
    memories = []
    memory_context = ""
    search_query = question

    if memory_manager and memory_manager.is_active():
        memories = memory_manager.search_memories(question, user_id=user_id, limit=3)
        trace["relevant_memories"] = memories
        if memories:
            memory_context = "\n".join([f"- {m['memory']}" for m in memories if m.get("memory")])
            # Disambiguate follow-up questions (e.g. 'what are its moons?')
            resolved = llm_client.disambiguate_query(question, memories)
            if resolved and resolved.strip() != question.strip():
                search_query = resolved.strip()
                trace["disambiguated_query"] = search_query

    # Algorithm 1 Line 2: Decide whether retrieval is required
    do_retrieve = should_retrieve(search_query, llm_client)
    trace["should_retrieve"] = do_retrieve

    if not do_retrieve:
        # Algorithm 1: No retrieval path (generate directly without external documents)
        trace["execution_path"] = "Direct Generation (should_retrieve = False)"
        direct_answer = generate_answer(question, None, llm_client, memory_context=memory_context)
        
        # Add interaction to Mem0
        if memory_manager and memory_manager.is_active():
            memory_manager.add_memory([
                {"role": "user", "content": question},
                {"role": "assistant", "content": direct_answer}
            ], user_id=user_id)

        return {
            "answer": direct_answer,
            "trace": trace
        }

    # =========================================================================
    # AGENTIC RETRIEVAL LOOP:
    # Model's own relevance critique [ISREL] decides whether to accept passages,
    # retry with expanded k, or terminate after MAX_RETRIES.
    # =========================================================================
    attempts = 0
    relevant_passages = []
    retrieval_trace = []

    while not relevant_passages and attempts < MAX_RETRIES:
        current_k = k * (attempts + 1)
        passages = retriever.retrieve(search_query, k=current_k)
        
        evaluations = []
        for p in passages:
            rel_label = is_relevant(search_query, p["text"], llm_client)
            evaluations.append({
                "id": p["id"],
                "score": p.get("score", 0.0),
                "passage": p,
                "isrel": rel_label
            })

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

    # Record full multi-attempt retrieval trace
    trace["retrieval_trace"] = retrieval_trace
    trace["retry_triggered"] = len(retrieval_trace) > 1

    # For UI & backwards compatibility, log the latest retrieval attempt
    if retrieval_trace:
        latest_evals = retrieval_trace[-1]["evaluations"]
        trace["retrieved_passages"] = [e["passage"] for e in latest_evals]
        trace["relevance_evaluations"] = [
            {"id": e["id"], "score": e["score"], "isrel": e["isrel"]}
            for e in latest_evals
        ]

    # Post-Loop Handling: If no relevant passages found across all retry attempts
    if not relevant_passages:
        trace["execution_path"] = "Retrieved -> All Irrelevant across retries -> Ungrounded Fallback"
        ungrounded_answer = generate_answer(question, None, llm_client, memory_context=memory_context)

        if memory_manager and memory_manager.is_active():
            memory_manager.add_memory([
                {"role": "user", "content": question},
                {"role": "assistant", "content": ungrounded_answer}
            ], user_id=user_id)

        return {
            "answer": ungrounded_answer,
            "trace": trace
        }

    # If relevant passages survived the agent loop
    trace["execution_path"] = f"Retrieved (Attempt {attempts}) -> Found {len(relevant_passages)} Relevant Passage(s)"

    # Algorithm 1 Line 6-9: For each relevant passage, generate candidate answer and evaluate ISSUP
    candidates = []
    support_priority = {"Fully supported": 3, "Partially supported": 2, "No support": 1}

    for p in relevant_passages:
        cand_ans = generate_answer(question, p["text"], llm_client, memory_context=memory_context)
        sup_label = is_supported(question, p["text"], cand_ans, llm_client)
        candidates.append({
            "passage_id": p["id"],
            "passage_text": p["text"],
            "candidate_answer": cand_ans,
            "issup": sup_label,
            "rank_score": support_priority.get(sup_label, 0)
        })

    trace["candidates"] = candidates

    # Algorithm 1 Section 3.3 Selection: Rank candidates by support level
    if candidates:
        # Sort candidates descending by rank_score
        candidates.sort(key=lambda x: x["rank_score"], reverse=True)
        best_candidate = candidates[0]
        trace["selected_candidate_idx"] = 0
        final_answer = best_candidate["candidate_answer"]
    else:
        final_answer = generate_answer(question, None, llm_client, memory_context=memory_context)

    # Add interaction to Mem0 memory store
    if memory_manager and memory_manager.is_active():
        memory_manager.add_memory([
            {"role": "user", "content": question},
            {"role": "assistant", "content": final_answer}
        ], user_id=user_id)

    return {
        "answer": final_answer,
        "trace": trace
    }


def baseline_rag_pipeline(
    question: str,
    retriever: TFIDFRetriever,
    llm_client: GroqSelfRAGClient,
    k: int = 3
) -> Dict[str, Any]:
    """
    Standard Baseline RAG pipeline: always retrieves top-k passages, concatenates them,
    and generates an answer in one step without reflection tokens (no should_retrieve, no ISREL, no ISSUP).
    """
    passages = retriever.retrieve(question, k=k)
    concatenated_context = "\n---\n".join([f"[{p['id']}] {p['text']}" for p in passages])
    answer = llm_client.generate_answer(question, concatenated_context)

    return {
        "answer": answer,
        "trace": {
            "question": question,
            "retrieved_passages": passages,
            "concatenated_context": concatenated_context
        }
    }
