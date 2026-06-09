"""Pytest fixtures and mocked httpx client for testing."""

import json
import os
import sys
import tempfile
from typing import Any, Dict, Generator, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.config import Settings
from src.data.loader import Dataset, DatasetRow


def _make_openrouter_response(content_text: str, prompt_tokens: int = 50, completion_tokens: int = 10):
    """Build a dict that looks like an OpenRouter /chat/completions response."""
    return {
        "choices": [{"message": {"content": content_text}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


class MockHttpxResponse:
    """Mock httpx.Response that returns an OpenRouter-shaped JSON payload."""

    def __init__(self, data: dict):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class MockHttpxClient:
    """Mock httpx.AsyncClient context manager returning predictable responses."""

    def __init__(self):
        self._responses: List[dict] = []
        self._index = 0
        self._side_effect = None

    # Support `async with httpx.AsyncClient(...) as client:`
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def set_response(self, text: str, prompt_tokens: int = 50, completion_tokens: int = 10):
        """All subsequent calls return this response."""
        self._responses = [_make_openrouter_response(text, prompt_tokens, completion_tokens)]
        self._index = 0
        self._side_effect = None

    def set_sequence(self, responses: List[Dict[str, Any]]):
        """Cycle through these responses in order."""
        self._responses = [
            _make_openrouter_response(
                r.get("text", ""),
                r.get("input_tokens", 50),
                r.get("output_tokens", 10),
            )
            for r in responses
        ]
        self._index = 0
        self._side_effect = None

    async def post(self, url, *, headers=None, json=None, **kwargs):
        if self._side_effect is not None:
            raise self._side_effect

        if not self._responses:
            data = _make_openrouter_response("positive")
        elif self._index < len(self._responses):
            data = self._responses[self._index]
        else:
            # Repeat last response
            data = self._responses[-1]

        self._index += 1
        return MockHttpxResponse(data)


@pytest.fixture
def mock_anthropic():
    """Fixture that provides a mock httpx client and patches httpx.AsyncClient in experiment modules."""
    mock_client = MockHttpxClient()

    # We need one shared instance that is returned by every `httpx.AsyncClient(...)` call
    # in the experiment modules. We do this by replacing the class with a callable that
    # returns the same instance each time.
    def _client_factory(*args, **kwargs):
        return mock_client

    with patch("src.experiments.zero_shot.httpx.AsyncClient", side_effect=_client_factory):
        yield mock_client


@pytest.fixture
def sample_dataset() -> Dataset:
    """Fixture that returns a small sample dataset."""
    rows = [
        DatasetRow(text="I love this product, it's amazing!", label="positive"),
        DatasetRow(text="This is terrible, I hate it.", label="negative"),
        DatasetRow(text="It's okay, nothing special.", label="neutral"),
        DatasetRow(text="Best purchase ever, highly recommend!", label="positive"),
        DatasetRow(text="Waste of money, very disappointed.", label="negative"),
        DatasetRow(text="It's decent for the price.", label="neutral"),
        DatasetRow(text="Absolutely fantastic quality!", label="positive"),
        DatasetRow(text="The worst experience of my life.", label="negative"),
        DatasetRow(text="It's fine, does what it says.", label="neutral"),
        DatasetRow(text="I'm so happy with this product!", label="positive"),
    ]
    return Dataset(
        rows=rows,
        labels=["positive", "negative", "neutral"],
        label_counts={"positive": 4, "negative": 3, "neutral": 3},
        file_path="test_data.csv",
    )


@pytest.fixture
def sample_csv_path() -> Generator[str, None, None]:
    """Fixture that creates a temporary CSV file."""
    content = "text,label\n"
    content += "I love this product!,positive\n"
    content += "This is terrible.,negative\n"
    content += "It's okay.,neutral\n"
    content += "Amazing quality!,positive\n"
    content += "Very poor.,negative\n"

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    ) as f:
        f.write(content)
        path = f.name

    yield path
    os.unlink(path)


@pytest.fixture
def sample_jsonl_path() -> Generator[str, None, None]:
    """Fixture that creates a temporary JSONL file."""
    content = ""
    content += json.dumps({"text": "Great product!", "label": "positive"}) + "\n"
    content += json.dumps({"text": "Terrible service.", "label": "negative"}) + "\n"
    content += json.dumps({"text": "It's okay.", "label": "neutral"}) + "\n"

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    ) as f:
        f.write(content)
        path = f.name

    yield path
    os.unlink(path)


@pytest.fixture
def test_settings():
    """Fixture that provides test settings with a test database path."""
    return Settings(
        openrouter_api_key="test-key",
        database_path=":memory:",
        experiment_timeout_seconds=30,
        few_shot_example_count=4,
        prompt_optimization_rounds=1,
        lora_max_samples=5,
    )


@pytest.fixture
async def test_db():
    """Fixture that provides a test database instance."""
    from src.db.models import Database

    db = Database(db_path=":memory:")
    await db.initialize()
    return db


@pytest.fixture
def experiment_metrics_dicts():
    """Fixture providing experiment metrics for decision matrix testing."""
    return {
        "Zero-Shot": {
            "accuracy": 0.65,
            "f1_score": 0.62,
            "bleu": 0.65,
            "latency_ms": 1500.0,
            "cost_usd": 0.15,
            "training_time_seconds": 0.0,
            "complexity": "low",
        },
        "Few-Shot": {
            "accuracy": 0.78,
            "f1_score": 0.76,
            "bleu": 0.78,
            "latency_ms": 2500.0,
            "cost_usd": 0.35,
            "training_time_seconds": 0.0,
            "complexity": "low",
        },
        "Optimized Prompt": {
            "accuracy": 0.82,
            "f1_score": 0.81,
            "bleu": 0.82,
            "latency_ms": 3000.0,
            "cost_usd": 0.55,
            "training_time_seconds": 0.0,
            "complexity": "medium",
        },
        "LoRA Fine-Tune": {
            "accuracy": 0.91,
            "f1_score": 0.90,
            "bleu": 0.91,
            "latency_ms": 500.0,
            "cost_usd": 0.50,
            "training_time_seconds": 600.0,
            "complexity": "high",
        },
    }
