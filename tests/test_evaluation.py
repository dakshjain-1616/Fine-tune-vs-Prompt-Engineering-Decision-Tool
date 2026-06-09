"""Tests for the evaluation metrics and decision matrix modules."""

import pytest

from src.evaluation.decision import (
    DecisionMatrix,
    DecisionRow,
    compute_decision_matrix,
    recommend_winner,
)
from src.evaluation.metrics import (
    ExperimentMetrics,
    MetricsCalculator,
    compute_accuracy,
    compute_bleu,
    compute_cost_usd,
    compute_f1,
    compute_latency_ms,
)


class TestMetrics:
    """Tests for metric computation functions."""

    def test_accuracy_perfect(self):
        """Test accuracy with perfect predictions."""
        acc = compute_accuracy(["a", "b", "c"], ["a", "b", "c"])
        assert acc == 1.0

    def test_accuracy_zero(self):
        """Test accuracy with all wrong predictions."""
        acc = compute_accuracy(["a", "b"], ["c", "d"])
        assert acc == 0.0

    def test_accuracy_partial(self):
        """Test accuracy with partial matches."""
        acc = compute_accuracy(["a", "b", "a"], ["a", "c", "a"])
        assert acc == 2.0 / 3.0

    def test_accuracy_empty(self):
        """Test accuracy with empty lists."""
        assert compute_accuracy([], []) == 0.0
        assert compute_accuracy(["a"], []) == 0.0

    def test_accuracy_mismatched_lengths(self):
        """Test accuracy with mismatched prediction/reference lengths."""
        acc = compute_accuracy(["a", "b", "c"], ["a", "b"])
        assert acc == 1.0  # only compares first 2

    def test_f1_perfect(self):
        """Test F1 with perfect predictions."""
        f1 = compute_f1(["a", "b"], ["a", "b"])
        assert f1 == 1.0

    def test_f1_zero(self):
        """Test F1 with all wrong predictions."""
        f1 = compute_f1(["a", "a"], ["b", "b"])
        assert f1 == 0.0

    def test_f1_mismatched_lengths(self):
        """Test F1 with mismatched lengths."""
        f1 = compute_f1(["a", "b"], ["a"])
        assert f1 == 1.0  # only compares first 1

    def test_bleu_exact_match(self):
        """Test BLEU with exact matches."""
        bleu = compute_bleu(["a", "b"], ["a", "b"])
        assert bleu == 1.0

    def test_bleu_no_match(self):
        """Test BLEU with no matches."""
        bleu = compute_bleu(["a"], ["b"])
        assert bleu == 0.0

    def test_latency(self):
        """Test latency computation."""
        latency = compute_latency_ms(100.0, 110.0, num_calls=5)
        assert latency == 2000.0  # 10s / 5 calls = 2s = 2000ms

    def test_latency_zero_calls(self):
        """Test latency with zero calls."""
        assert compute_latency_ms(100.0, 110.0, 0) == 0.0

    def test_cost_computation(self):
        """Test cost computation."""
        cost = compute_cost_usd(
            input_tokens=100_000,
            output_tokens=10_000,
            input_cost_per_million=15.0,
            output_cost_per_million=75.0,
        )
        expected = (100_000 / 1_000_000) * 15.0 + (10_000 / 1_000_000) * 75.0
        assert cost == pytest.approx(expected)

    def test_cost_zero_tokens(self):
        """Test cost with zero tokens."""
        assert compute_cost_usd(0, 0) == 0.0


class TestMetricsCalculator:
    """Tests for the MetricsCalculator class."""

    def test_compute_all_metrics(self):
        """Test computing all metrics at once."""
        metrics = MetricsCalculator.compute(
            predictions=["a", "b", "a"],
            references=["a", "c", "a"],
            start_time=100.0,
            end_time=120.0,
            num_api_calls=3,
            input_tokens=1000,
            output_tokens=500,
            complexity="low",
        )
        assert metrics.accuracy == 2.0 / 3.0
        assert isinstance(metrics.f1_score, float)
        assert metrics.latency_ms > 0
        assert metrics.cost_usd > 0
        assert metrics.complexity == "low"
        assert metrics.training_time_seconds == 0.0

    def test_to_dict(self):
        """Test metrics to dict conversion."""
        metrics = ExperimentMetrics(
            accuracy=0.85,
            f1_score=0.82,
            bleu=0.85,
            latency_ms=1500.0,
            cost_usd=0.25,
            training_time_seconds=0.0,
            complexity="low",
        )
        d = metrics.to_dict()
        assert d["accuracy"] == 0.85
        assert d["f1_score"] == 0.82
        assert d["complexity"] == "low"  # complexity persisted so it round-trips through DB


class TestDecisionMatrix:
    """Tests for the decision matrix builder and recommendation engine."""

    def test_decision_matrix_empty(self):
        """Test decision matrix with no results."""
        matrix = compute_decision_matrix({})
        assert matrix.winner == ""
        assert "No experiment results" in matrix.rationale

    def test_decision_matrix_single(self):
        """Test decision matrix with a single approach."""
        metrics = {
            "Zero-Shot": ExperimentMetrics(
                accuracy=0.7, f1_score=0.68, latency_ms=1000.0,
                cost_usd=0.10, training_time_seconds=0.0, complexity="low",
            )
        }
        matrix = compute_decision_matrix(metrics)
        assert matrix.winner == "Zero-Shot"
        assert len(matrix.rows) == 1

    def test_decision_matrix_multiple(self, experiment_metrics_dicts):
        """Test decision matrix with multiple approaches picks correctly."""
        metrics_map = {
            name: ExperimentMetrics(**d)
            for name, d in experiment_metrics_dicts.items()
        }
        matrix = compute_decision_matrix(metrics_map, target_metric="f1_score")
        assert len(matrix.rows) == 4
        assert matrix.winner != ""
        assert all(r.verdict != "" for r in matrix.rows)

    def test_best_performance_wins(self, experiment_metrics_dicts):
        """Test the best performing approach wins."""
        metrics_map = {
            name: ExperimentMetrics(**d)
            for name, d in experiment_metrics_dicts.items()
        }
        matrix = compute_decision_matrix(metrics_map, target_metric="f1_score")
        # LoRA Fine-Tune has the best F1 (0.90), so should be recommended or at least strong
        lora_row = [r for r in matrix.rows if r.approach == "LoRA Fine-Tune"][0]
        assert lora_row.verdict in ("RECOMMENDED", "Strong alternative")

    def test_recommend_winner(self, experiment_metrics_dicts):
        """Test the quick recommendation function."""
        metrics_map = {
            name: ExperimentMetrics(**d)
            for name, d in experiment_metrics_dicts.items()
        }
        winner, rationale = recommend_winner(metrics_map)
        assert winner != ""
        assert len(rationale) > 10

    def test_decision_row_to_dict(self):
        """Test DecisionRow to_dict conversion."""
        row = DecisionRow(
            approach="Test",
            accuracy=0.9,
            f1_score=0.88,
            verdict="RECOMMENDED",
        )
        d = row.to_dict()
        assert d["approach"] == "Test"
        assert d["accuracy"] == 0.9
        assert d["verdict"] == "RECOMMENDED"

    def test_decision_matrix_to_dict(self):
        """Test DecisionMatrix to_dict conversion."""
        matrix = DecisionMatrix(
            rows=[DecisionRow(approach="A", verdict="RECOMMENDED")],
            winner="A",
            rationale="Best option.",
        )
        d = matrix.to_dict()
        assert d["winner"] == "A"
        assert len(d["rows"]) == 1