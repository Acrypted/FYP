"""
LLM client wrapper.
"""

from __future__ import annotations

import json
from typing import List, Dict, Any, Optional

try:
    import openai
except ImportError:  # pragma: no cover - optional dependency
    openai = None


class OpenAIWrapper:
    """
    Thin wrapper around the OpenAI Chat Completions API.
    """

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.2):
        if openai is None:
            raise ImportError("openai package is required for OpenAIWrapper")
        self.model = model
        self.temperature = temperature
        self.client = openai.OpenAI() if hasattr(openai, "OpenAI") else openai

    def complete(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.client, "chat"):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            return response.choices[0].message.content
        # Fallback for older API signature
        response = self.client.ChatCompletion.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return response["choices"][0]["message"]["content"]

    def structured_json(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        raw = self.complete(messages)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Attempt to recover JSON substring
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(raw[start : end + 1])
                except json.JSONDecodeError:
                    pass
        return {}
