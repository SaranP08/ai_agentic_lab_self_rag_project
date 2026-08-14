"""
Groq LLM Client & Strict Reflection Token Parsers for Self-RAG.

Includes:
- Automatic exponential backoff & retry for RateLimitError (HTTP 429).
- Robust parsing with safe fallbacks:
  - should_retrieve: defaults to True
  - is_relevant: defaults to Irrelevant
  - is_supported: defaults to No support
"""

import os
import time
import logging
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIError

logger = logging.getLogger(__name__)


class GroqSelfRAGClient:
    """
    LLM API wrapper for Groq supporting Self-RAG reflection token prompts,
    automatic RateLimitError handling with exponential backoff, and answer generation.
    """

    def __init__(
        self,
        model_name: str = "llama-3.1-8b-instant",
        fallback_model: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None
    ):
        """
        Initialize Groq client.

        :param model_name: Primary model identifier on Groq (e.g. llama-3.1-8b-instant, llama-3.3-70b-versatile).
        :param fallback_model: Fallback model identifier if primary model's rate limit is reached.
        :param api_key: Optional API key. If omitted, groq package checks GROQ_API_KEY environment variable.
        """
        load_dotenv()
        self.model_name = model_name
        self.fallback_model = fallback_model
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable or api_key argument must be provided.")
        self.client = Groq(api_key=self.api_key)

    def _call_llm(
        self,
        prompt: str,
        system_prompt: str = "You are an intelligent, helpful AI assistant.",
        max_tokens: int = 1024,
        temperature: float = 0.1,
        max_retries: int = 4
    ) -> str:
        """
        Helper to invoke Groq Chat Completions API with automated rate limit exponential backoff.
        """
        current_model = self.model_name

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=current_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content.strip()

            except RateLimitError as e:
                wait_time = 2.5 * (attempt + 1)
                logger.warning(f"Groq Rate Limit encountered on {current_model}. Retrying in {wait_time:.1f}s (Attempt {attempt+1}/{max_retries})...")
                print(f"[RateLimit] 429 hit on {current_model}. Pausing {wait_time:.1f}s before retry...")
                time.sleep(wait_time)
                
                # Switch to fallback model on second retry if available
                if attempt >= 1 and self.fallback_model and current_model != self.fallback_model:
                    print(f"[RateLimit] Switching to fallback model: {self.fallback_model}")
                    current_model = self.fallback_model

            except APIError as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    wait_time = 2.5 * (attempt + 1)
                    print(f"[RateLimit] 429 error. Pausing {wait_time:.1f}s before retry...")
                    time.sleep(wait_time)
                else:
                    raise e

        # Final attempt
        response = self.client.chat.completions.create(
            model=current_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()

    def should_retrieve(self, question: str) -> bool:
        """
        Self-RAG Retrieve Token Prompter.
        Judges whether finding external reference documents is helpful or necessary.
        """
        system_prompt = "You are an evaluation module that determines whether retrieval of external documents is necessary."
        prompt = (
            f"Question: {question}\n\n"
            "Instruction: Make a judgment on whether finding external reference documents is helpful or necessary "
            "to provide detailed factual grounding or evidence to answer the question above.\n"
            "Rules:\n"
            "- For simple arithmetic (e.g. 2+2) or common zero-retrieval questions, respond No.\n"
            "- For specific factual, scientific, historical, or domain questions, respond Yes.\n"
            "Respond with only one word: Yes or No. No explanation."
        )
        raw_output = self._call_llm(prompt, system_prompt, max_tokens=32, temperature=0.0)

        # Robust case-insensitive parsing with safe default
        clean_text = raw_output.lower()
        if "no" in clean_text and "yes" not in clean_text:
            return False
        if "yes" in clean_text:
            return True

        return True

    def is_relevant(self, question: str, passage: str) -> str:
        """
        Self-RAG ISREL Token Prompter.
        Evaluates whether a retrieved passage provides useful information to solve the question.
        Returns: 'Relevant' or 'Irrelevant'.
        """
        system_prompt = "You are an evaluation module that critiques document passage relevance."
        prompt = (
            f"Question: {question}\n\n"
            f"Passage: {passage}\n\n"
            "Instruction: Judge whether the passage above contains relevant and useful information to answer the question.\n"
            "Respond with only one word: Relevant or Irrelevant. No explanation."
        )
        raw_output = self._call_llm(prompt, system_prompt, max_tokens=32, temperature=0.0)

        clean_text = raw_output.lower()
        if "irrelevant" in clean_text:
            return "Irrelevant"
        if "relevant" in clean_text:
            return "Relevant"

        # Safe fallback
        return "Irrelevant"

    def is_supported(self, question: str, passage: str, candidate_answer: str) -> str:
        """
        Self-RAG ISSUP Token Prompter.
        Evaluates whether the candidate answer is factually supported by the passage.
        Returns: 'Fully supported', 'Partially supported', or 'No support'.
        """
        system_prompt = "You are an evaluation module that critiques factual grounding in reference text."
        prompt = (
            f"Question: {question}\n\n"
            f"Reference Passage: {passage}\n\n"
            f"Candidate Answer: {candidate_answer}\n\n"
            "Instruction: Evaluate the degree of factual grounding of the candidate answer based strictly on the reference passage.\n"
            "Choose exactly one of the following labels:\n"
            "- Fully supported: All claims in the candidate answer are directly verified by the passage.\n"
            "- Partially supported: Some claims are supported, but others lack direct evidence in the passage.\n"
            "- No support: The candidate answer contradicts or has no evidentiary support in the passage.\n\n"
            "Respond with only the label: Fully supported, Partially supported, or No support. No explanation."
        )
        raw_output = self._call_llm(prompt, system_prompt, max_tokens=32, temperature=0.0)

        clean_text = raw_output.lower()
        if "fully supported" in clean_text:
            return "Fully supported"
        if "partially supported" in clean_text:
            return "Partially supported"
        if "no support" in clean_text or "not supported" in clean_text:
            return "No support"

        return "No support"

    def generate_answer(
        self,
        question: str,
        passage: Optional[str] = None,
        memory_context: Optional[str] = None
    ) -> str:
        """
        Self-RAG Generation Step.
        Generates an answer conditioned on a single passage (or unconditioned if passage is None)
        and optional user personal memory context.
        """
        system_prompt = (
            "You are a helpful, accurate assistant. Provide clear, direct, and factually grounded answers."
        )

        memory_section = ""
        if memory_context and memory_context.strip():
            memory_section = f"\nRelevant User Profile / Preferences:\n{memory_context}\n"

        if passage and passage.strip():
            prompt = (
                f"{memory_section}"
                f"Reference Context Passage:\n{passage}\n\n"
                f"Question: {question}\n\n"
                "Instruction: Answer the question using the information in the reference passage above. "
                "Be concise, accurate, and completely grounded in the text."
            )
        else:
            prompt = (
                f"{memory_section}"
                f"Question: {question}\n\n"
                "Instruction: Answer the question directly and concisely based on your general knowledge."
            )

        return self._call_llm(prompt, system_prompt, max_tokens=512, temperature=0.2)

    def disambiguate_query(self, query: str, memories: List[Dict[str, Any]]) -> str:
        """
        Use stored Mem0 memories to resolve pronouns and contextual ambiguities in follow-up queries.
        E.g., Query: 'what are its moons?' + Memory: 'User asked about Jupiter' -> 'What are Jupiter's moons?'
        """
        if not memories:
            return query

        mem_text = "\n".join([f"- {m.get('memory', '')}" for m in memories if m.get('memory')])
        prompt = (
            f"User Memories & History:\n{mem_text}\n\n"
            f"User Query: {query}\n\n"
            "Instruction: If the user query is ambiguous, contains pronouns (e.g. 'its', 'they', 'that planet'), "
            "or refers to previous context, rewrite it into a self-contained search query. "
            "If the query is already self-contained, output it unchanged. "
            "Output ONLY the rewritten query text. No explanation."
        )
        rewritten = self._call_llm(prompt, system_prompt="You are a query contextualization module.", max_tokens=64, temperature=0.0)
        return rewritten.strip()
