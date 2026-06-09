"""FastAPI routes for the decision tool API."""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from src.config import get_settings
from src.data.loader import load_dataset
from src.db.models import Database, ExperimentStatus
from src.evaluation.decision import compute_decision_matrix
from src.evaluation.metrics import ExperimentMetrics
from src.experiments.zero_shot import ZeroShotExperiment
from src.experiments.few_shot import FewShotExperiment
from src.experiments.prompt_optimizer import PromptOptimizerExperiment
from src.experiments.lora_finetune import LoRAFineTuneExperiment

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory tracking for running experiments
_running_experiments: Dict[str, asyncio.Task] = {}


@router.post("/experiment/start")
async def start_experiment(
    task_description: str,
    data_path: str,
    target_metric: str = "f1_score",
    target_value: float = 0.85,
    budget: float = 10.0,
    run_zero_shot: bool = True,
    run_few_shot: bool = True,
    run_optimized: bool = True,
    run_lora: bool = True,
) -> Dict[str, Any]:
    """Start a full experiment suite (all 4 approaches).

    Args:
        task_description: Description of the classification task.
        data_path: Path to the dataset file (CSV/JSONL).
        target_metric: Primary metric ('f1_score', 'accuracy', 'bleu').
        target_value: Target value for the primary metric.
        budget: Maximum budget in USD.
        run_zero_shot: Whether to run zero-shot experiment.
        run_few_shot: Whether to run few-shot experiment.
        run_optimized: Whether to run prompt optimizer experiment.
        run_lora: Whether to run LoRA fine-tune experiment.

    Returns:
        Dict with experiment_id and status.
    """
    settings = get_settings()
    db = Database(settings.database_path)
    await db.initialize()

    # Load dataset
    try:
        dataset = load_dataset(data_path)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Create experiment record
    experiment_id = await db.create_experiment(
        task_description=task_description,
        metadata={
            "target_metric": target_metric,
            "target_value": target_value,
            "budget": budget,
            "data_path": data_path,
            "dataset_size": dataset.size,
            "num_labels": dataset.num_labels,
        },
    )

    # Launch experiment runner as background task
    task = asyncio.create_task(
        _run_experiments(
            experiment_id=experiment_id,
            dataset=dataset,
            task_description=task_description,
            target_metric=target_metric,
            target_value=target_value,
            budget=budget,
            run_zero_shot=run_zero_shot,
            run_few_shot=run_few_shot,
            run_optimized=run_optimized,
            run_lora=run_lora,
        )
    )
    _running_experiments[experiment_id] = task

    return {
        "experiment_id": experiment_id,
        "status": "PENDING",
        "message": "Experiment started. Check /experiment/{id}/status for updates.",
    }


@router.get("/experiment/{experiment_id}/status")
async def get_experiment_status(experiment_id: str) -> Dict[str, Any]:
    """Get the current status of an experiment group."""
    settings = get_settings()
    db = Database(settings.database_path)
    await db.initialize()

    experiment = await db.get_experiment(experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found.")

    results = await db.get_results(experiment_id)

    return {
        "experiment_id": experiment.experiment_id,
        "task_description": experiment.task_description,
        "status": experiment.status.value,
        "created_at": experiment.created_at,
        "updated_at": experiment.updated_at,
        "results": [
            {
                "result_id": r.result_id,
                "approach": r.approach,
                "status": r.status.value,
                "has_metrics": bool(r.metrics),
                "error_message": r.error_message,
            }
            for r in results
        ],
    }


@router.get("/experiment/{experiment_id}/results")
async def get_experiment_results(experiment_id: str) -> Dict[str, Any]:
    """Get the full results and decision matrix for an experiment."""
    settings = get_settings()
    db = Database(settings.database_path)
    await db.initialize()

    experiment = await db.get_experiment(experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found.")

    results = await db.get_results(experiment_id)

    # Build metrics map for decision matrix
    metrics_map: Dict[str, ExperimentMetrics] = {}
    for r in results:
        if r.metrics:
            metrics_map[r.approach] = ExperimentMetrics(**r.metrics)

    # Compute decision matrix
    target_metric = experiment.metadata.get("target_metric", "f1_score")
    decision_matrix = compute_decision_matrix(metrics_map, target_metric)

    return {
        "experiment_id": experiment.experiment_id,
        "task_description": experiment.task_description,
        "status": experiment.status.value,
        "results": [
            {
                "approach": r.approach,
                "status": r.status.value,
                "metrics": r.metrics,
                "error_message": r.error_message,
                "started_at": r.started_at,
                "completed_at": r.completed_at,
            }
            for r in results
        ],
        "decision_matrix": decision_matrix.to_dict(),
    }


async def _run_experiments(
    experiment_id: str,
    dataset,
    task_description: str,
    target_metric: str = "f1_score",
    target_value: float = 0.85,
    budget: float = 10.0,
    run_zero_shot: bool = True,
    run_few_shot: bool = True,
    run_optimized: bool = True,
    run_lora: bool = True,
) -> None:
    """Run all selected experiments and store results."""
    settings = get_settings()
    db = Database(settings.database_path)

    await db.update_experiment_status(experiment_id, ExperimentStatus.RUNNING)

    experiments = []
    if run_zero_shot:
        experiments.append(ZeroShotExperiment(dataset, task_description))
    if run_few_shot:
        experiments.append(FewShotExperiment(dataset, task_description))
    if run_optimized:
        experiments.append(PromptOptimizerExperiment(dataset, task_description))
    if run_lora:
        experiments.append(LoRAFineTuneExperiment(dataset, task_description))

    for exp in experiments:
        # Create result record
        result_id = await db.create_result(experiment_id, exp.get_name())

        # Run experiment
        result = await exp.run()

        # Store result
        metrics_dict = result.metrics.to_dict() if result.metrics else {}
        error_msg = result.error_message if result.status in ("FAILED", "TIMEOUT") else None
        status = ExperimentStatus.COMPLETED if result.status == "COMPLETED" else (
            ExperimentStatus.TIMEOUT if result.status == "TIMEOUT" else ExperimentStatus.FAILED
        )
        await db.update_result(result_id, status, metrics_dict, error_msg)

    await db.update_experiment_status(experiment_id, ExperimentStatus.COMPLETED)