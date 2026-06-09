"""Zero-shot experiment: sends raw prompt to Claude without examples."""

import time
from typing import List, Tuple

import httpx

from src.config import get_settings
from src.data.loader import Dataset
from src.experiments.base import BaseExperiment

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class ZeroShotExperiment(BaseExperiment):
    """Zero-shot baseline experiment using Claude via OpenRouter.

    Sends a raw prompt with no examples, asking Claude to classify each
    text according to the task description. Measures baseline performance.
    """

    def __init__(self, dataset: Dataset, task_description: str):
        super().__init__(dataset, task_description)
        self.settings = get_settings()

    def get_name(self) -> str:
        return "Zero-Shot"

    async def _call_claude(self, messages: list, system: str = None) -> tuple:
        """Call Claude via OpenRouter. Returns (content_text, prompt_tokens, completion_tokens)."""
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        all_messages = []
        if system:
            all_messages.append({"role": "system", "content": system})
        all_messages.extend(messages)
        payload = {
            "model": self.settings.anthropic_model_id,
            "messages": all_messages,
            "max_tokens": self.settings.anthropic_max_tokens,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            return content, prompt_tokens, completion_tokens

    async def _execute(self) -> Tuple[List[str], str, int, int, int]:
        """Run zero-shot classification via OpenRouter.

        Returns:
            Tuple of (predictions, raw_output, input_tokens, output_tokens, num_api_calls).
        """
        texts = self.dataset.get_texts()
        label_names = ", ".join(self.dataset.labels)
        predictions: List[str] = []
        total_input_tokens = 0
        total_output_tokens = 0

        # Build the system prompt
        system_prompt = (
            f"You are a text classifier. Given a text, classify it into exactly one of the following "
            f"labels: {label_names}\n\n"
            f"Task: {self.task_description}\n\n"
            f"Respond with ONLY the label name, nothing else."
        )

        user_prompt_template = "Text: {text}\n\nLabel:"

        for text in texts:
            user_prompt = user_prompt_template.format(text=text)

            content, prompt_tokens, completion_tokens = await self._call_claude(
                messages=[{"role": "user", "content": user_prompt}],
                system=system_prompt,
            )

            # Extract the label from response
            label = content.strip().lower()
            # Simple extraction: check if any known label is in the response
            best_label = self._extract_label(label, self.dataset.labels)
            predictions.append(best_label)

            total_input_tokens += prompt_tokens
            total_output_tokens += completion_tokens

        return (
            predictions,
            str(predictions),
            total_input_tokens,
            total_output_tokens,
            len(texts),
        )

    @staticmethod
    def _extract_label(response: str, valid_labels: List[str]) -> str:
        """Extract the most likely label from the model's response."""
        response_lower = response.strip().lower()

        # Check for exact match
        for label in valid_labels:
            if label.lower() == response_lower:
                return label

        # Check for substring match
        for label in valid_labels:
            if label.lower() in response_lower:
                return label

        # Fallback: return the first valid label (prevents crash)
        return valid_labels[0] if valid_labels else "unknown"
