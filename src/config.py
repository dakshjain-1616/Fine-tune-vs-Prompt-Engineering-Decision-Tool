"""Configuration management for the Fine-tune vs Prompt Engineering Decision Tool."""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Settings:
    """Application settings, loaded from environment variables with sensible defaults."""

    # API Keys
    openrouter_api_key: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY", "")
    )
    huggingface_token: str = field(
        default_factory=lambda: os.environ.get("HUGGINGFACE_TOKEN", "")
    )

    # Model IDs
    anthropic_model_id: str = field(
        default_factory=lambda: os.environ.get(
            "OPENROUTER_MODEL_ID", "anthropic/claude-opus-4.8"
        )
    )
    phi_2_model_id: str = field(
        default_factory=lambda: os.environ.get("PHI_2_MODEL_ID", "microsoft/phi-2")
    )
    llama_3_8b_model_id: str = field(
        default_factory=lambda: os.environ.get(
            "LLAMA_3_8B_MODEL_ID", "unsloth/llama-3-8b-bnb-4bit"
        )
    )

    # Default experiment parameters
    max_examples_per_label: int = int(os.environ.get("MAX_EXAMPLES_PER_LABEL", "5"))
    few_shot_example_count: int = int(os.environ.get("FEW_SHOT_EXAMPLE_COUNT", "8"))
    prompt_optimization_rounds: int = int(
        os.environ.get("PROMPT_OPTIMIZATION_ROUNDS", "3")
    )
    experiment_timeout_seconds: int = int(
        os.environ.get("EXPERIMENT_TIMEOUT_SECONDS", "120")
    )

    # LoRA fine-tuning params (CPU-friendly defaults)
    lora_r: int = int(os.environ.get("LORA_R", "8"))
    lora_alpha: int = int(os.environ.get("LORA_ALPHA", "16"))
    lora_dropout: float = float(os.environ.get("LORA_DROPOUT", "0.1"))
    lora_max_epochs: int = int(os.environ.get("LORA_MAX_EPOCHS", "3"))
    lora_learning_rate: float = float(os.environ.get("LORA_LEARNING_RATE", "2e-4"))
    lora_batch_size: int = int(os.environ.get("LORA_BATCH_SIZE", "4"))
    lora_max_samples: int = int(os.environ.get("LORA_MAX_SAMPLES", "200"))

    # Database
    database_path: str = field(
        default_factory=lambda: os.environ.get(
            "DATABASE_PATH", os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "experiments.db",
            )
        )
    )

    # Sample dataset path
    sample_data_path: str = field(
        default_factory=lambda: os.environ.get(
            "SAMPLE_DATA_PATH",
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "sample_data",
                "sentiment_sample.csv",
            ),
        )
    )

    # OpenRouter API defaults
    anthropic_max_tokens: int = int(os.environ.get("OPENROUTER_MAX_TOKENS", "512"))
    anthropic_temperature: float = float(os.environ.get("OPENROUTER_TEMPERATURE", "0.0"))

    # Decision matrix weights
    weight_performance: float = float(os.environ.get("WEIGHT_PERFORMANCE", "0.40"))
    weight_cost: float = float(os.environ.get("WEIGHT_COST", "0.25"))
    weight_latency: float = float(os.environ.get("WEIGHT_LATENCY", "0.15"))
    weight_complexity: float = float(os.environ.get("WEIGHT_COMPLEXITY", "0.20"))


# Global singleton
settings = Settings()


def get_settings() -> Settings:
    """Get the application settings singleton."""
    return settings