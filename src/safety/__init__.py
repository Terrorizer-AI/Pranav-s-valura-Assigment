"""Synchronous, LLM-free safety guard."""
from src.safety.guard import check, BLOCK_MESSAGES

__all__ = ["check", "BLOCK_MESSAGES"]
