#!/usr/bin/env python3
"""CLI entry point for the Fine-tune vs Prompt Engineering Decision Tool.

Usage:
    python -m src.cli run --task "Classify sentiment" --data data.csv --target-f1 0.85 --budget 10
    python -m src.cli list
    python -m src.cli status <experiment_id>
"""

import asyncio
import json
import os
import sys
from typing import Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
)

# Ensure src is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import get_settings
from src.data.loader import load_dataset, validate_dataset
from src.db.models import Database, ExperimentStatus
from src.evaluation.decision import compute_decision_matrix
from src.evaluation.metrics import ExperimentMetrics
from src.experiments.zero_shot import ZeroShotExperiment
from src.experiments.few_shot import FewShotExperiment
from src.experiments.prompt_optimizer import PromptOptimizerExperiment
from src.experiments.lora_finetune import LoRAFineTuneExperiment

app = typer.Typer(
    name="finetune-vs-prompt",
    help="Run structured experiments to determine whether fine-tuning or "
    "prompt engineering is right for your task.",
)
console = Console()


@app.command()
def run(
    task: str = typer.Option(
        ..., "--task", "-t", help="Description of the classification task."
    ),
    data: str = typer.Option(
        ..., "--data", "-d", help="Path to dataset file (CSV or JSONL)."
    ),
    target_f1: float = typer.Option(
        0.85,
        "--target-f1",
        help="Target F1 score (0.0 to 1.0).",
        min=0.0,
        max=1.0,
    ),
    target_accuracy: float = typer.Option(
        0.85,
        "--target-accuracy",
        help="Target accuracy (0.0 to 1.0).",
        min=0.0,
        max=1.0,
    ),
    budget: float = typer.Option(
        10.0,
        "--budget", "-b",
        help="Maximum budget in USD.",
        min=0.0,
    ),
    metric: str = typer.Option(
        "f1_score",
        "--metric", "-m",
        help="Primary metric: f1_score, accuracy, or bleu.",
    ),
    skip_zero_shot: bool = typer.Option(
        False, "--skip-zero-shot", help="Skip zero-shot experiment."
    ),
    skip_few_shot: bool = typer.Option(
        False, "--skip-few-shot", help="Skip few-shot experiment."
    ),
    skip_optimized: bool = typer.Option(
        False, "--skip-optimized", help="Skip prompt optimizer experiment."
    ),
    skip_lora: bool = typer.Option(
        False, "--skip-lora", help="Skip LoRA fine-tune experiment."
    ),
    output: Optional[str] = typer.Option(
        None,
        "--output", "-o",
        help="Path to save results as JSON.",
    ),
) -> None:
    """Run all experiments and show the decision matrix."""
    settings = get_settings()

    # Validate API key
    if not settings.openrouter_api_key:
        console.print(
            "[bold red]ERROR:[/bold red] OPENROUTER_API_KEY not set. "
            "Set it in your environment or .env file.",
        )
        raise typer.Exit(code=1)

    # Load and validate dataset
    try:
        dataset = load_dataset(data)
        issues = validate_dataset(dataset)
        if issues:
            for issue in issues:
                console.print(f"[yellow]Warning:[/yellow] {issue}")
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[bold red]Dataset error:[/bold red] {e}")
        raise typer.Exit(code=1)

    console.print(f"[green]Loaded dataset:[/green] {dataset.size} rows, {dataset.num_labels} labels")
    console.print(f"[green]Labels:[/green] {', '.join(dataset.labels)}")

    # Create experiment in DB
    db = Database(settings.database_path)
    experiment_id = asyncio.run(
        db.create_experiment(
            task_description=task,
            metadata={
                "target_f1": target_f1,
                "target_accuracy": target_accuracy,
                "budget": budget,
                "metric": metric,
                "dataset_size": dataset.size,
                "num_labels": dataset.num_labels,
            },
        )
    )

    # Build experiment list
    experiments = []
    if not skip_zero_shot:
        experiments.append(ZeroShotExperiment(dataset, task))
    if not skip_few_shot:
        experiments.append(FewShotExperiment(dataset, task))
    if not skip_optimized:
        experiments.append(PromptOptimizerExperiment(dataset, task))
    if not skip_lora:
        experiments.append(LoRAFineTuneExperiment(dataset, task))

    if not experiments:
        console.print("[bold red]No experiments selected to run.[/bold red]")
        raise typer.Exit(code=1)

    asyncio.run(db.update_experiment_status(experiment_id, ExperimentStatus.RUNNING))

    # Run experiments with progress
    results_map: Dict[str, Dict[str, Any]] = {}
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        overall_task = progress.add_task(
            "[cyan]Running experiments...", total=len(experiments)
        )

        for exp in experiments:
            exp_name = exp.get_name()
            progress.print(f"\n[bold]Starting {exp_name}...[/bold]")

            result_id = asyncio.run(
                db.create_result(experiment_id, exp_name)
            )

            result = asyncio.run(exp.run())

            metrics_dict = result.metrics.to_dict() if result.metrics else {}
            error_msg = (
                result.error_message
                if result.status in ("FAILED", "TIMEOUT")
                else None
            )
            status_enum = (
                ExperimentStatus.COMPLETED
                if result.status == "COMPLETED"
                else (
                    ExperimentStatus.TIMEOUT
                    if result.status == "TIMEOUT"
                    else ExperimentStatus.FAILED
                )
            )
            asyncio.run(
                db.update_result(result_id, status_enum, metrics_dict, error_msg)
            )

            if result.status == "COMPLETED":
                progress.print(
                    f"  [green]✓[/green] {exp_name}: "
                    f"F1={result.metrics.f1_score:.3f}, "
                    f"Acc={result.metrics.accuracy:.3f}, "
                    f"Cost=${result.metrics.cost_usd:.4f}"
                )
            elif result.status == "TIMEOUT":
                progress.print(f"  [yellow]⚠[/yellow] {exp_name}: TIMEOUT")
            else:
                progress.print(
                    f"  [red]✗[/red] {exp_name}: FAILED - {result.error_message[:100]}"
                )

            results_map[exp_name] = {
                "status": result.status,
                "metrics": metrics_dict,
                "error": error_msg,
            }

            progress.update(overall_task, advance=1)

    progress.print("\n")

    asyncio.run(
        db.update_experiment_status(experiment_id, ExperimentStatus.COMPLETED)
    )

    # Build metrics map for decision
    metrics_map: Dict[str, ExperimentMetrics] = {}
    for name, r in results_map.items():
        if r["metrics"]:
            metrics_map[name] = ExperimentMetrics(**r["metrics"])

    # Compute decision matrix
    decision = compute_decision_matrix(metrics_map, metric)

    # Display results table
    console.print("\n[bold]📊 Results Table[/bold]")
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Approach")
    table.add_column("Status")
    table.add_column(f"{metric.replace('_', ' ').title()}")
    table.add_column("Latency (ms)")
    table.add_column("Cost (USD)")
    table.add_column("Complexity")
    table.add_column("Verdict")

    for row in decision.rows:
        status_display = results_map.get(row.approach, {}).get("status", "?")
        table.add_row(
            row.approach,
            status_display,
            f"{getattr(row, metric):.3f}",
            f"{row.latency_ms:.1f}",
            f"${row.cost_usd:.4f}",
            row.complexity,
            f"[bold]{row.verdict}[/bold]",
        )

    console.print(table)

    # Winner
    console.print(f"\n[bold green]🏆 Winner: {decision.winner}[/bold green]")
    console.print("[bold]Rationale:[/bold]")
    console.print(decision.rationale)

    console.print(f"\nExperiment ID: {experiment_id}")

    # Save output if requested
    if output:
        output_data = {
            "experiment_id": experiment_id,
            "task_description": task,
            "results": results_map,
            "decision_matrix": decision.to_dict(),
        }
        with open(output, "w") as f:
            json.dump(output_data, f, indent=2)
        console.print(f"[green]Results saved to:[/green] {output}")


@app.command()
def list_experiments(
    limit: int = typer.Option(20, "--limit", "-l", help="Number of experiments to show."),
) -> None:
    """List recent experiments."""
    settings = get_settings()
    db = Database(settings.database_path)
    experiments = asyncio.run(db.list_experiments(limit=limit))

    if not experiments:
        console.print("No experiments found.")
        return

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Experiment ID")
    table.add_column("Task")
    table.add_column("Status")
    table.add_column("Created")

    for exp in experiments:
        table.add_row(
            exp.experiment_id[:8] + "...",
            exp.task_description[:50],
            exp.status.value,
            exp.created_at[:19],
        )

    console.print(table)


@app.command()
def status(
    experiment_id: str = typer.Argument(..., help="Experiment ID to check."),
) -> None:
    """Show status of a specific experiment."""
    settings = get_settings()
    db = Database(settings.database_path)
    exp = asyncio.run(db.get_experiment(experiment_id))

    if exp is None:
        console.print(f"[red]Experiment {experiment_id} not found.[/red]")
        raise typer.Exit(code=1)

    console.print(f"[bold]Experiment:[/bold] {exp.experiment_id}")
    console.print(f"[bold]Task:[/bold] {exp.task_description}")
    console.print(f"[bold]Status:[/bold] {exp.status.value}")
    console.print(f"[bold]Created:[/bold] {exp.created_at}")

    results = asyncio.run(db.get_results(experiment_id))
    if results:
        console.print("\n[bold]Results:[/bold]")
        for r in results:
            console.print(f"  {r.approach}: {r.status.value}")


def main() -> None:
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()