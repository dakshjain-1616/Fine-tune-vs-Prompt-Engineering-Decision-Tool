"""Streamlit UI for the Fine-tune vs Prompt Engineering Decision Tool."""

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

# Adjust path to import from src
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from src.config import get_settings
from src.data.loader import load_dataset, validate_dataset
from src.db.models import Database, ExperimentStatus
from src.evaluation.decision import compute_decision_matrix
from src.evaluation.metrics import ExperimentMetrics
from src.experiments.zero_shot import ZeroShotExperiment
from src.experiments.few_shot import FewShotExperiment
from src.experiments.prompt_optimizer import PromptOptimizerExperiment
from src.experiments.lora_finetune import LoRAFineTuneExperiment

st.set_page_config(
    page_title="Fine-tune vs Prompt Engineering Decision Tool",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ Fine-tune vs Prompt Engineering Decision Tool")
st.markdown(
    "Run structured experiments to determine whether fine-tuning or "
    "prompt engineering is the right approach for your task."
)

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")

    # API Key
    api_key = st.text_input(
        "ANTHROPIC_API_KEY",
        type="password",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
        help="Required for Claude API calls",
    )
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key

    # Task description
    task_description = st.text_area(
        "Task Description",
        value="Classify the sentiment of text as positive, negative, or neutral.",
        help="Describe the classification task in natural language.",
    )

    # Target metric and value
    col1, col2 = st.columns(2)
    with col1:
        target_metric = st.selectbox(
            "Target Metric",
            options=["f1_score", "accuracy", "bleu"],
            index=0,
        )
    with col2:
        target_value = st.slider(
            "Target Value",
            min_value=0.0,
            max_value=1.0,
            value=0.85,
            step=0.05,
        )

    # Budget
    budget = st.slider(
        "Budget (USD)",
        min_value=1.0,
        max_value=100.0,
        value=10.0,
        step=1.0,
        help="Maximum budget for API calls and compute.",
    )

    # Experiment selection
    st.subheader("Experiments to Run")
    run_zero_shot = st.checkbox("Zero-Shot", value=True)
    run_few_shot = st.checkbox("Few-Shot", value=True)
    run_optimized = st.checkbox("Optimized Prompt", value=True)
    run_lora = st.checkbox("LoRA Fine-Tune", value=True)

# Main area
tab1, tab2 = st.tabs(["Run Experiments", "Results"])

tab1.subheader("Upload Dataset & Run")

uploaded_file = tab1.file_uploader(
    "Upload a CSV or JSONL dataset",
    type=["csv", "jsonl"],
    help="CSV must have 'text' and 'label' columns. JSONL must have 'text' and 'label' keys.",
)

# Sample data option
use_sample = tab1.checkbox(
    "Use sample data instead",
    value=False,
    help="Use the built-in 100-row sentiment analysis sample dataset.",
)


def run_all_experiments(
    dataset_path: str,
    task_desc: str,
    target_metric: str,
    target_value: float,
    budget: float,
    run_zs: bool,
    run_fs: bool,
    run_opt: bool,
    run_lora: bool,
) -> Dict[str, Any]:
    """Run all selected experiments and return results."""
    settings = get_settings()
    dataset = load_dataset(dataset_path)
    issues = validate_dataset(dataset)
    if issues:
        return {"status": "ERROR", "message": "\n".join(issues)}

    # Initialize DB
    db = Database(settings.database_path)

    import asyncio

    async def _run():
        experiment_id = await db.create_experiment(
            task_description=task_desc,
            metadata={
                "target_metric": target_metric,
                "target_value": target_value,
                "budget": budget,
                "dataset_size": dataset.size,
                "num_labels": dataset.num_labels,
            },
        )

        await db.update_experiment_status(experiment_id, ExperimentStatus.RUNNING)

        experiments = []
        if run_zs:
            experiments.append(ZeroShotExperiment(dataset, task_desc))
        if run_fs:
            experiments.append(FewShotExperiment(dataset, task_desc))
        if run_opt:
            experiments.append(PromptOptimizerExperiment(dataset, task_desc))
        if run_lora:
            experiments.append(LoRAFineTuneExperiment(dataset, task_desc))

        results_list = []
        total = len(experiments)
        progress_bar = st.progress(0, text="Starting experiments...")
        status_text = st.empty()

        for i, exp in enumerate(experiments):
            result_id = await db.create_result(experiment_id, exp.get_name())

            status_text.text(f"Running: {exp.get_name()}...")
            result = await exp.run()

            metrics_dict = result.metrics.to_dict() if result.metrics else {}
            error_msg = (
                result.error_message
                if result.status in ("FAILED", "TIMEOUT")
                else None
            )
            status = (
                ExperimentStatus.COMPLETED
                if result.status == "COMPLETED"
                else (
                    ExperimentStatus.TIMEOUT
                    if result.status == "TIMEOUT"
                    else ExperimentStatus.FAILED
                )
            )
            await db.update_result(result_id, status, metrics_dict, error_msg)

            results_list.append(
                {
                    "approach": exp.get_name(),
                    "status": result.status,
                    "metrics": result.metrics.to_dict(),
                    "error": error_msg,
                }
            )

            progress_bar.progress(
                (i + 1) / total,
                text=f"Completed: {exp.get_name()} ({result.status})",
            )

        await db.update_experiment_status(experiment_id, ExperimentStatus.COMPLETED)
        status_text.text("All experiments completed!")
        progress_bar.progress(1.0, text="Done!")

        return {"experiment_id": experiment_id, "results": results_list}

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(_run())
    finally:
        loop.close()


if tab1.button("🚀 Run Experiments", type="primary", use_container_width=True):
    # Determine dataset path
    if use_sample:
        dataset_path = get_settings().sample_data_path
    elif uploaded_file is not None:
        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=os.path.splitext(uploaded_file.name)[1]
        ) as tmp:
            tmp.write(uploaded_file.getvalue())
            dataset_path = tmp.name
    else:
        tab1.error("Please upload a dataset or select 'Use sample data'.")
        st.stop()

    if not api_key:
        tab1.error("ANTHROPIC_API_KEY is required. Please set it in the sidebar.")
        st.stop()

    # Run experiments
    result = run_all_experiments(
        dataset_path=dataset_path,
        task_desc=task_description,
        target_metric=target_metric,
        target_value=target_value,
        budget=budget,
        run_zs=run_zero_shot,
        run_fs=run_few_shot,
        run_opt=run_optimized,
        run_lora=run_lora,
    )

    if result.get("status") == "ERROR":
        tab1.error(f"Dataset validation failed: {result['message']}")
        st.stop()

    # Store results in session state for the results tab
    st.session_state["last_results"] = result
    st.session_state["target_metric"] = target_metric
    st.success(f"Experiments completed! Experiment ID: {result['experiment_id']}")

# Results tab
with tab2:
    if "last_results" not in st.session_state:
        st.info("Run experiments first to see results here.")
        st.stop()

    results = st.session_state["last_results"]
    tgt_metric = st.session_state.get("target_metric", "f1_score")

    st.subheader("📊 Experiment Results")

    # Build results table
    rows_data = []
    for r in results["results"]:
        rows_data.append(
            {
                "Approach": r["approach"],
                "Status": r["status"],
                "Accuracy": f"{r['metrics'].get('accuracy', 0):.3f}",
                "F1 Score": f"{r['metrics'].get('f1_score', 0):.3f}",
                "Latency (ms)": f"{r['metrics'].get('latency_ms', 0):.1f}",
                "Cost (USD)": f"${r['metrics'].get('cost_usd', 0):.4f}",
                "Training Time (s)": f"{r['metrics'].get('training_time_seconds', 0):.1f}",
                "Complexity": r["metrics"].get("complexity", "N/A"),
                "Error": r.get("error", ""),
            }
        )

    df = pd.DataFrame(rows_data)
    st.dataframe(df, use_container_width=True)

    # Build decision matrix
    metrics_map: Dict[str, ExperimentMetrics] = {}
    for r in results["results"]:
        if r["metrics"]:
            metrics_map[r["approach"]] = ExperimentMetrics(**r["metrics"])

    if metrics_map:
        decision_matrix = compute_decision_matrix(metrics_map, tgt_metric)

        st.subheader("🏆 Decision Matrix")

        # Color-coded decision matrix
        matrix_data = []
        for row in decision_matrix.rows:
            matrix_data.append(
                {
                    "Approach": row.approach,
                    tgt_metric.replace("_", " ").title(): f"{getattr(row, tgt_metric):.3f}",
                    "Latency (ms)": f"{row.latency_ms:.1f}",
                    "Cost (USD)": f"${row.cost_usd:.4f}",
                    "Complexity": row.complexity,
                    "Verdict": row.verdict,
                }
            )

        matrix_df = pd.DataFrame(matrix_data)

        # Color coding for verdicts
        def color_verdict(val: str) -> str:
            if val == "RECOMMENDED":
                return "background-color: #90EE90; font-weight: bold"
            elif val == "Strong alternative":
                return "background-color: #ADD8E6"
            elif val == "Viable option":
                return "background-color: #FFFACD"
            else:
                return "background-color: #FFB6C1"

        styled_df = matrix_df.style.map(color_verdict, subset=["Verdict"])
        st.dataframe(styled_df, use_container_width=True)

        # Winner and rationale
        st.subheader(f"✅ Winner: {decision_matrix.winner}")

        st.markdown("**Rationale:**")
        st.text(decision_matrix.rationale)

        # Metrics comparison chart
        st.subheader("📈 Metric Comparison")

        chart_data = []
        for row in decision_matrix.rows:
            chart_data.append(
                {
                    "Approach": row.approach,
                    f"{tgt_metric.replace('_', ' ').title()}": getattr(row, tgt_metric),
                    "Cost (USD)": min(row.cost_usd, 1.0),  # Cap for visibility
                    "Latency (ms)": min(row.latency_ms / 1000, 1.0),
                }
            )

        chart_df = pd.DataFrame(chart_data)
        chart_df.set_index("Approach", inplace=True)
        st.bar_chart(chart_df)

        # Show experiment ID
        st.caption(f"Experiment ID: {results['experiment_id']}")
    else:
        st.warning("No valid metrics available to compute decision matrix.")