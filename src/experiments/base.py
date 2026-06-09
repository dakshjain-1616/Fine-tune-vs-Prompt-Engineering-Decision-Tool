"""Abstract base class for all experiments with timeout and error handling."""

import asyncio
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config import get_settings
from src.data.loader import Dataset
from src.evaluation.metrics import ExperimentMetrics, MetricsCalculator


@dataclass
class ExperimentResult:
    """Result container for an experiment run."""

    approach: str = ""
    status: str = ""  # "COMPLETED", "FAILED", "TIMEOUT"
    metrics: ExperimentMetrics = field(default_factory=ExperimentMetrics)
    predictions: List[str] = field(default_factory=list)
    error_message: str = ""
    raw_output: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    num_api_calls: int = 0
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approach": self.approach,
            "status": self.status,
            "metrics": self.metrics.to_dict(),
            "predictions_count": len(self.predictions),
            "error_message": self.error_message,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "num_api_calls": self.num_api_calls,
            "latency_ms": (self.end_time - self.start_time) * 1000 if self.end_time > self.start_time else 0,
        }


class BaseExperiment(ABC):
    """Abstract base class for all experiment types.

    Each experiment implements the _run() method with its specific logic.
    The run() method handles timeout, error wrapping, and status tracking.
    """

    def __init__(self, dataset: Dataset, task_description: str):
        self.dataset = dataset
        self.task_description = task_description
        self.settings = get_settings()
        self._timeout_seconds = self.settings.experiment_timeout_seconds

    async def run(self) -> ExperimentResult:
        """Run the experiment with timeout and error handling.

        Returns an ExperimentResult with status, metrics, and any error info.
        This method never raises — all errors are captured in the result.
        """
        result = ExperimentResult(approach=self.get_name())
        result.start_time = time.time()

        try:
            # Run with timeout
            predictions, raw_output, input_tokens, output_tokens, num_api_calls = (
                await asyncio.wait_for(
                    self._execute(),
                    timeout=self._timeout_seconds,
                )
            )
            result.end_time = time.time()

            # Store raw outputs
            result.predictions = predictions
            result.raw_output = raw_output
            result.input_tokens = input_tokens
            result.output_tokens = output_tokens
            result.num_api_calls = num_api_calls

            # Compute metrics against ground truth
            references = self.dataset.get_labels()
            # Adjust references length to match predictions
            if len(references) > len(predictions):
                references = references[: len(predictions)]

            result.metrics = MetricsCalculator.compute(
                predictions=predictions,
                references=references,
                start_time=result.start_time,
                end_time=result.end_time,
                num_api_calls=num_api_calls,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                training_time_seconds=self._get_training_time(),
                complexity=self._get_complexity(),
            )

            result.status = "COMPLETED"

        except asyncio.TimeoutError:
            result.end_time = time.time()
            result.status = "TIMEOUT"
            result.error_message = (
                f"Experiment timed out after {self._timeout_seconds} seconds."
            )
        except Exception as e:
            result.end_time = time.time()
            result.status = "FAILED"
            result.error_message = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"

        return result

    @abstractmethod
    async def _execute(self):
        """Execute the experiment logic.

        Returns:
            Tuple of (predictions, raw_output, input_tokens, output_tokens, num_api_calls)
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return the human-readable name of this experiment approach."""
        ...

    def _get_training_time(self) -> float:
        """Return training time in seconds (overridden by training-based experiments)."""
        return 0.0

    def _get_complexity(self) -> str:
        """Return complexity level: 'low', 'medium', or 'high'."""
        return "low"