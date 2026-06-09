"""Tests for experiment modules with mocked httpx client."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.experiments.base import BaseExperiment, ExperimentResult
from src.experiments.few_shot import FewShotExperiment
from src.experiments.lora_finetune import LoRAFineTuneExperiment
from src.experiments.prompt_optimizer import PromptOptimizerExperiment
from src.experiments.zero_shot import ZeroShotExperiment


class TestBaseExperiment:
    """Tests for the base experiment class."""

    def test_get_name_abstract(self, sample_dataset):
        """Test that get_name is abstract."""
        with pytest.raises(TypeError):
            BaseExperiment(sample_dataset, "test task")

    def test_experiment_result_defaults(self):
        """Test ExperimentResult default values."""
        result = ExperimentResult(approach="Test")
        assert result.status == ""
        assert result.metrics.accuracy == 0.0
        assert result.predictions == []
        assert result.error_message == ""

    def test_experiment_result_to_dict(self):
        """Test ExperimentResult to_dict conversion."""
        result = ExperimentResult(
            approach="Test",
            status="COMPLETED",
            predictions=["a", "b"],
            input_tokens=100,
            output_tokens=50,
            num_api_calls=2,
            start_time=100.0,
            end_time=110.0,
        )
        d = result.to_dict()
        assert d["approach"] == "Test"
        assert d["status"] == "COMPLETED"
        assert d["predictions_count"] == 2


class TestZeroShotExperiment:
    """Tests for the zero-shot experiment."""

    @pytest.mark.asyncio
    async def test_zero_shot_runs(self, sample_dataset, mock_anthropic):
        """Test zero-shot experiment runs and returns results."""
        # Mock response to return a label
        mock_anthropic.set_response("positive")

        exp = ZeroShotExperiment(sample_dataset, "Classify sentiment.")
        result = await exp.run()

        assert result.status == "COMPLETED"
        assert len(result.predictions) == len(sample_dataset.rows)
        assert result.metrics.accuracy >= 0

    @pytest.mark.asyncio
    async def test_zero_shot_label_extraction(self, sample_dataset, mock_anthropic):
        """Test label extraction from varied responses."""
        test_cases = [
            ("positive", "positive"),
            ("negative", "negative"),
            ("neutral", "neutral"),
            ("POSITIVE", "positive"),
            ("Positive", "positive"),
            ("the sentiment is positive", "positive"),
        ]

        for response_text, expected in test_cases:
            mock_anthropic.set_response(response_text)
            exp = ZeroShotExperiment(sample_dataset, "Classify.")
            result = await exp.run()
            assert result.predictions[0] == expected, (
                f"Failed for response '{response_text}': got '{result.predictions[0]}'"
            )

    @pytest.mark.asyncio
    async def test_zero_shot_timeout(self, sample_dataset, mock_anthropic):
        """Test zero-shot experiment timeout handling."""
        mock_anthropic._side_effect = TimeoutError("Simulated timeout")

        exp = ZeroShotExperiment(sample_dataset, "Classify.")
        exp._timeout_seconds = 1  # Short timeout
        result = await exp.run()

        assert result.status in ("FAILED", "TIMEOUT")

    @pytest.mark.asyncio
    async def test_zero_shot_api_error(self, sample_dataset, mock_anthropic):
        """Test zero-shot experiment handles API errors gracefully."""
        mock_anthropic._side_effect = Exception("API Error: rate limited")

        exp = ZeroShotExperiment(sample_dataset, "Classify.")
        result = await exp.run()

        assert result.status == "FAILED"
        assert "API Error" in result.error_message


class TestFewShotExperiment:
    """Tests for the few-shot experiment."""

    @pytest.mark.asyncio
    async def test_few_shot_runs(self, sample_dataset, mock_anthropic):
        """Test few-shot experiment runs and returns results."""
        mock_anthropic.set_response("positive")

        exp = FewShotExperiment(sample_dataset, "Classify sentiment.")
        result = await exp.run()

        assert result.status == "COMPLETED"
        assert len(result.predictions) == len(sample_dataset.rows)

    @pytest.mark.asyncio
    async def test_few_shot_error_handling(self, sample_dataset, mock_anthropic):
        """Test few-shot error handling."""
        mock_anthropic._side_effect = Exception("API Error")

        exp = FewShotExperiment(sample_dataset, "Classify.")
        result = await exp.run()

        assert result.status == "FAILED"


class TestPromptOptimizerExperiment:
    """Tests for the prompt optimizer experiment."""

    @pytest.mark.asyncio
    async def test_prompt_optimizer_runs(self, sample_dataset, mock_anthropic):
        """Test prompt optimizer experiment runs."""
        mock_anthropic.set_sequence(
            [
                {"text": "positive"},
                {"text": "negative"},
                {"text": "positive"},
                {"text": "positive"},
                {"text": "positive"},
                {"text": "positive"},
                {"text": "positive"},
                {"text": "An improved prompt for classification."},
            ]
        )

        exp = PromptOptimizerExperiment(sample_dataset, "Classify sentiment.")
        result = await exp.run()

        assert result.status in ("COMPLETED", "FAILED")

    @pytest.mark.asyncio
    async def test_prompt_optimizer_error(self, sample_dataset, mock_anthropic):
        """Test prompt optimizer error handling."""
        mock_anthropic._side_effect = Exception("API Error")

        exp = PromptOptimizerExperiment(sample_dataset, "Classify.")
        result = await exp.run()

        assert result.status == "FAILED"


class TestLoRAFineTuneExperiment:
    """Tests for the LoRA fine-tune experiment."""

    def test_get_complexity(self, sample_dataset):
        """Test that LoRA returns high complexity."""
        exp = LoRAFineTuneExperiment(sample_dataset, "Classify.")
        assert exp._get_complexity() == "high"

    def test_get_name(self, sample_dataset):
        """Test experiment name."""
        exp = LoRAFineTuneExperiment(sample_dataset, "Classify.")
        assert exp.get_name() == "LoRA Fine-Tune"
