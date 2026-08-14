"""
Mem0 Memory Manager for Self-RAG Chatbot.
Provides persistent, personalized memory extraction and context retrieval per user.
Supports Mem0 Cloud API (with MEM0_API_KEY) and graceful fallback.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class Mem0Manager:
    """
    Manager for interacting with Mem0 memory platform.
    Manages long-term conversational memory, facts, and user preferences.
    """

    def __init__(self, api_key: Optional[str] = None):
        load_dotenv()
        self.api_key = api_key or os.getenv("MEM0_API_KEY")
        self.client = None
        self.enabled = False

        if self.api_key and self.api_key.strip():
            try:
                from mem0 import MemoryClient
                self.client = MemoryClient(api_key=self.api_key.strip())
                self.enabled = True
                logger.info("Mem0 Cloud Client successfully initialized.")
            except Exception as e:
                logger.warning(f"Failed to initialize Mem0 client: {e}")
                self.client = None
                self.enabled = False
        else:
            logger.info("MEM0_API_KEY not configured. Memory layer is in inactive/standby mode.")

    def set_api_key(self, api_key: str) -> bool:
        """Dynamically configure or update the Mem0 API key."""
        if not api_key or not api_key.strip():
            self.client = None
            self.enabled = False
            return False
        try:
            from mem0 import MemoryClient
            self.api_key = api_key.strip()
            self.client = MemoryClient(api_key=self.api_key)
            self.enabled = True
            return True
        except Exception as e:
            logger.error(f"Error setting Mem0 API key: {e}")
            self.enabled = False
            return False

    def is_active(self) -> bool:
        """Check if Mem0 client is configured and ready."""
        return bool(self.enabled and self.client)

    def search_memories(self, query: str, user_id: str = "default_user", limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search relevant memories for a user query.
        Returns list of dicts with 'id', 'memory', and 'score'.
        """
        if not self.is_active():
            return []

        try:
            results = self.client.search(query=query, user_id=user_id, limit=limit)
            # Response may be a list of dicts or a dict with "results"
            if isinstance(results, dict):
                memories = results.get("results", [])
            elif isinstance(results, list):
                memories = results
            else:
                memories = []

            formatted = []
            for item in memories:
                if isinstance(item, dict):
                    formatted.append({
                        "id": item.get("id", ""),
                        "memory": item.get("memory", item.get("text", "")),
                        "score": item.get("score", 0.0)
                    })
                elif isinstance(item, str):
                    formatted.append({"id": "", "memory": item, "score": 1.0})
            return formatted
        except Exception as e:
            logger.error(f"Error searching Mem0 memories: {e}")
            return []

    def add_memory(self, messages: List[Dict[str, str]], user_id: str = "default_user") -> bool:
        """
        Extract and store facts/memories from conversation messages.
        :param messages: List of {'role': 'user'|'assistant', 'content': str}
        """
        if not self.is_active() or not messages:
            return False

        try:
            self.client.add(messages, user_id=user_id)
            return True
        except Exception as e:
            logger.error(f"Error adding to Mem0: {e}")
            return False

    def get_all_memories(self, user_id: str = "default_user") -> List[Dict[str, Any]]:
        """Retrieve all stored memories for a user."""
        if not self.is_active():
            return []

        try:
            results = self.client.get_all(user_id=user_id)
            if isinstance(results, dict):
                memories = results.get("results", [])
            elif isinstance(results, list):
                memories = results
            else:
                memories = []

            formatted = []
            for item in memories:
                if isinstance(item, dict):
                    formatted.append({
                        "id": item.get("id", ""),
                        "memory": item.get("memory", item.get("text", "")),
                        "created_at": item.get("created_at", "")
                    })
            return formatted
        except Exception as e:
            logger.error(f"Error retrieving all Mem0 memories: {e}")
            return []

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a single memory by ID."""
        if not self.is_active() or not memory_id:
            return False
        try:
            self.client.delete(memory_id=memory_id)
            return True
        except Exception as e:
            logger.error(f"Error deleting memory {memory_id}: {e}")
            return False

    def clear_all_memories(self, user_id: str = "default_user") -> bool:
        """Delete all memories for a user."""
        if not self.is_active():
            return False
        try:
            self.client.delete_all(user_id=user_id)
            return True
        except Exception as e:
            logger.error(f"Error clearing memories for {user_id}: {e}")
            return False
