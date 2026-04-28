from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


class LLMClientError(RuntimeError):
    pass


class OpenRouterClient:
    """
    Minimal OpenRouter client using the OpenAI-compatible API.

    Requires:
        OPENROUTER_API_KEY=...
        OPENROUTER_MODEL=...

    Example free model:
        meta-llama/llama-3.3-70b-instruct:free

    Free model availability can change, so keep model selection configurable.
    """

    def __init__(self, model: str | None = None) -> None:
        load_dotenv()

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise LLMClientError(
                "Missing OPENROUTER_API_KEY. Add it to your .env file."
            )

        self.model = model or os.getenv(
            "OPENROUTER_MODEL",
            "google/gemma-4-31b-it:free",
        )

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4000,
    ) -> dict[str, Any]:
        """
        Generate a JSON object from the model.

        v1 approach:
        - Ask model to return JSON only.
        - Parse the result with json.loads.
        - Later we can add retries/repair.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content

        if content is None:
            raise LLMClientError("Model returned empty content.")

        return _parse_json_object(content)
    
    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content

        if content is None:
            raise LLMClientError("Model returned empty content.")

        return content.strip()


def _parse_json_object(text: str) -> dict[str, Any]:
    """
    Parse a JSON object from model output.

    Handles:
    - pure JSON
    - ```json fenced JSON
    - accidental prose before/after JSON
    """
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise LLMClientError(f"Could not find JSON object in model output:\n{cleaned}")

        candidate = cleaned[start : end + 1]

        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"Could not parse JSON from model output:\n{cleaned}") from exc

    if not isinstance(parsed, dict):
        raise LLMClientError("Expected JSON object at top level.")

    return parsed