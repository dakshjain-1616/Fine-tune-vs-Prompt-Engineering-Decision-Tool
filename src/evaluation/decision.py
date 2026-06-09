"""Decision matrix builder and recommendation engine."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.config import get_settings
from src.evaluation.metrics import ExperimentMetrics


@dataclass
class DecisionRow:
    """A single row in the decision matrix."""

    approach: str
    accuracy: float = 0.0
    f1_score: float = 0.0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    training_time_seconds: float = 0.0
    complexity: str = "low"
    verdict: str = ""

    def to_dict(self) -> Dict[str, float]:
        return {
            "approach": self.approach,
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "training_time_seconds": self.training_time_seconds,
            "complexity": self.complexity,
            "verdict": self.verdict,
        }


@dataclass
class DecisionMatrix:
    """The complete decision matrix with winner and rationale."""

    rows: List[DecisionRow] = field(default_factory=list)
    winner: str = ""
    rationale: str = ""

    def to_dict(self) -> Dict:
        return {
            "rows": [r.to_dict() for r in self.rows],
            "winner": self.winner,
            "rationale": self.rationale,
        }


_COMPLEXITY_ORDER = {"low": 1, "medium": 2, "high": 3}


def _normalize(values: List[float], higher_is_better: bool = True) -> List[float]:
    """Min-max normalize a list of values to [0, 1]."""
    if not values:
        return values
    min_v = min(values)
    max_v = max(values)
    if max_v == min_v:
        return [0.5] * len(values)
    if higher_is_better:
        return [(v - min_v) / (max_v - min_v) for v in values]
    else:
        return [(max_v - v) / (max_v - min_v) for v in values]


def compute_decision_matrix(
    metrics_map: Dict[str, ExperimentMetrics],
    target_metric: str = "f1_score",
) -> DecisionMatrix:
    """Build a decision matrix from experiment results and recommend a winner.

    Uses weighted scoring based on performance, cost, latency, and complexity,
    where the weights are defined in settings.

    Args:
        metrics_map: Dict mapping approach name to ExperimentMetrics.
        target_metric: Which metric to prioritize ('f1_score', 'accuracy', 'bleu').

    Returns:
        A DecisionMatrix with all rows scored and a winner with rationale.
    """
    settings = get_settings()
    approaches = list(metrics_map.keys())

    if not approaches:
        return DecisionMatrix(
            rows=[], winner="", rationale="No experiment results available."
        )

    # Build rows
    rows: List[DecisionRow] = []
    for approach in approaches:
        m = metrics_map[approach]
        rows.append(
            DecisionRow(
                approach=approach,
                accuracy=m.accuracy,
                f1_score=m.f1_score,
                latency_ms=m.latency_ms,
                cost_usd=m.cost_usd,
                training_time_seconds=m.training_time_seconds,
                complexity=m.complexity,
            )
        )

    # Compute weighted scores
    perf_values = [getattr(r, target_metric) for r in rows]
    cost_values = [r.cost_usd for r in rows]
    latency_values = [r.latency_ms for r in rows]
    complexity_values = [_COMPLEXITY_ORDER.get(r.complexity, 2) for r in rows]

    norm_perf = _normalize(perf_values, higher_is_better=True)
    norm_cost = _normalize(cost_values, higher_is_better=False)
    norm_latency = _normalize(latency_values, higher_is_better=False)
    norm_complexity = _normalize(complexity_values, higher_is_better=False)

    w_perf = settings.weight_performance
    w_cost = settings.weight_cost
    w_latency = settings.weight_latency
    w_complexity = settings.weight_complexity

    scores: List[float] = []
    for i in range(len(rows)):
        score = (
            w_perf * norm_perf[i]
            + w_cost * norm_cost[i]
            + w_latency * norm_latency[i]
            + w_complexity * norm_complexity[i]
        )
        scores.append(score)

    # Assign verdicts and find winner
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    winner_idx = sorted_indices[0]

    for i, idx in enumerate(sorted_indices):
        if i == 0:
            rows[idx].verdict = "RECOMMENDED"
        elif scores[idx] >= scores[sorted_indices[0]] * 0.9:
            rows[idx].verdict = "Strong alternative"
        elif scores[idx] >= scores[sorted_indices[0]] * 0.7:
            rows[idx].verdict = "Viable option"
        else:
            rows[idx].verdict = "Not recommended"

    winner_approach = rows[winner_idx].approach
    winner_score = scores[winner_idx]
    winner_metrics = metrics_map[winner_approach]

    # Build rationale
    rationale_parts = [
        f"Winner: {winner_approach} ",
        f"(weighted score: {winner_score:.3f})",
        f"\nPerformance ({target_metric}): {getattr(winner_metrics, target_metric, 0.0):.3f}",
        f"\nCost: ${winner_metrics.cost_usd:.4f}",
        f"\nLatency: {winner_metrics.latency_ms:.1f}ms per call",
        f"\nComplexity: {winner_metrics.complexity}",
    ]

    if len(approaches) > 1:
        runner_up = rows[sorted_indices[1]]
        rationale_parts.append(
            f"\n\nRunner-up: {runner_up.approach} (score: {scores[sorted_indices[1]]:.3f})"
        )

    rationale_parts.append(
        "\n\nTradeoffs:"
    )

    for i, idx in enumerate(sorted_indices):
        if i == 0:
            continue  # skip winner
        r = rows[idx]
        m = metrics_map[r.approach]
        if getattr(m, target_metric, 0) > getattr(winner_metrics, target_metric, 0):
            rationale_parts.append(
                f"\n- {r.approach} has better {target_metric} ({getattr(m, target_metric, 0):.3f}) "
                f"but higher complexity/cost"
            )
        elif r.cost_usd < winner_metrics.cost_usd * 0.5:
            rationale_parts.append(
                f"\n- {r.approach} is significantly cheaper (${r.cost_usd:.4f} vs ${winner_metrics.cost_usd:.4f})"
            )

    return DecisionMatrix(
        rows=rows,
        winner=winner_approach,
        rationale="".join(rationale_parts),
    )


def recommend_winner(
    metrics_map: Dict[str, ExperimentMetrics],
    target_metric: str = "f1_score",
) -> Tuple[str, str]:
    """Quick recommendation without full decision matrix.

    Returns:
        Tuple of (winner_name, rationale).
    """
    matrix = compute_decision_matrix(metrics_map, target_metric)
    return matrix.winner, matrix.rationale