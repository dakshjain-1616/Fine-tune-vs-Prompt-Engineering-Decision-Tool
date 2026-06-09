"""Metrics computation for experiment evaluation."""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class ExperimentMetrics:
    """All computed metrics for a single experiment approach."""

    accuracy: float = 0.0
    f1_score: float = 0.0
    bleu: float = 0.0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    training_time_seconds: float = 0.0
    complexity: str = "low"  # "low", "medium", "high"

    def to_dict(self) -> Dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "bleu": self.bleu,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "training_time_seconds": self.training_time_seconds,
            "complexity": self.complexity,
        }


def compute_accuracy(predictions: List[str], references: List[str]) -> float:
    """Compute accuracy between predicted and reference labels.

    Args:
        predictions: List of predicted labels.
        references: List of ground truth labels.

    Returns:
        Accuracy score between 0.0 and 1.0.
    """
    if not predictions or not references:
        return 0.0
    if len(predictions) != len(references):
        min_len = min(len(predictions), len(references))
        predictions = predictions[:min_len]
        references = references[:min_len]
    return float(accuracy_score(references, predictions))


def compute_f1(
    predictions: List[str],
    references: List[str],
    average: str = "weighted",
) -> float:
    """Compute F1 score between predicted and reference labels.

    Args:
        predictions: List of predicted labels.
        references: List of ground truth labels.
        average: Averaging method ('weighted', 'macro', 'micro').

    Returns:
        F1 score between 0.0 and 1.0.
    """
    if not predictions or not references:
        return 0.0
    if len(predictions) != len(references):
        min_len = min(len(predictions), len(references))
        predictions = predictions[:min_len]
        references = references[:min_len]
    try:
        return float(f1_score(references, predictions, average=average, zero_division=0.0))
    except Exception:
        return 0.0


def compute_bleu(predictions: List[str], references: List[str]) -> float:
    """Compute a simple BLEU-like score (unigram precision) for label tasks.

    For classification tasks with exact label matching, this is equivalent to accuracy.
    For generation tasks, a more sophisticated BLEU would be used.

    Returns:
        Score between 0.0 and 1.0.
    """
    if not predictions or not references:
        return 0.0
    if len(predictions) != len(references):
        min_len = min(len(predictions), len(references))
        predictions = predictions[:min_len]
        references = references[:min_len]

    matches = sum(1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower())
    return matches / len(predictions)


def compute_latency_ms(start_time: float, end_time: float, num_calls: int = 1) -> float:
    """Compute average latency in milliseconds per API call.

    Args:
        start_time: Timestamp when the experiment started.
        end_time: Timestamp when the experiment ended.
        num_calls: Number of API calls made.

    Returns:
        Average latency in milliseconds per call.
    """
    elapsed = end_time - start_time
    if num_calls == 0:
        return 0.0
    return (elapsed / num_calls) * 1000.0


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_million: float = 15.0,
    output_cost_per_million: float = 75.0,
) -> float:
    """Compute API cost in USD.

    Default pricing is for Claude Opus 4.8 ($15/M input tokens, $75/M output tokens).

    Args:
        input_tokens: Total input tokens used.
        output_tokens: Total output tokens used.
        input_cost_per_million: Cost per million input tokens.
        output_cost_per_million: Cost per million output tokens.

    Returns:
        Cost in USD.
    """
    return (input_tokens / 1_000_000) * input_cost_per_million + (
        output_tokens / 1_000_000
    ) * output_cost_per_million


class MetricsCalculator:
    """Calculator that computes all metrics for experiment results."""

    @staticmethod
    def compute(
        predictions: List[str],
        references: List[str],
        start_time: float,
        end_time: float,
        num_api_calls: int = 1,
        input_tokens: int = 0,
        output_tokens: int = 0,
        input_cost_per_million: float = 15.0,
        output_cost_per_million: float = 75.0,
        training_time_seconds: float = 0.0,
        complexity: str = "low",
    ) -> ExperimentMetrics:
        """Compute all standard metrics from experiment results."""
        accuracy = compute_accuracy(predictions, references)
        f1 = compute_f1(predictions, references)
        bleu = compute_bleu(predictions, references)
        latency_ms = compute_latency_ms(start_time, end_time, num_api_calls)
        cost_usd = compute_cost_usd(
            input_tokens, output_tokens, input_cost_per_million, output_cost_per_million
        )

        return ExperimentMetrics(
            accuracy=accuracy,
            f1_score=f1,
            bleu=bleu,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            training_time_seconds=training_time_seconds,
            complexity=complexity,
        )