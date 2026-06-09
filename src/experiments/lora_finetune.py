"""LoRA fine-tuning experiment using PEFT on phi-2 (CPU-friendly)."""

import os
import time
from typing import List, Optional, Tuple

import numpy as np

from src.config import get_settings
from src.data.loader import Dataset
from src.experiments.base import BaseExperiment


class LoRAFineTuneExperiment(BaseExperiment):
    """LoRA fine-tuning experiment using PEFT with microsoft/phi-2 on CPU.

    Fine-tunes a small language model (phi-2, 2.7B params) with LoRA adapters
    on the provided dataset, then evaluates on a held-out test split.
    Runs on CPU with optimizations for memory efficiency.
    """

    def __init__(self, dataset: Dataset, task_description: str):
        super().__init__(dataset, task_description)
        self.settings = get_settings()
        self._training_time = 0.0
        self._model = None
        self._tokenizer = None

    def get_name(self) -> str:
        return "LoRA Fine-Tune"

    def _get_training_time(self) -> float:
        return self._training_time

    def _get_complexity(self) -> str:
        return "high"

    async def _execute(self) -> Tuple[List[str], str, int, int, int]:
        """Run LoRA fine-tuning and evaluation.

        Returns:
            Tuple of (predictions, raw_output, input_tokens, output_tokens, num_api_calls).
        """
        # Import ML libraries inside the method to allow graceful failure
        # if dependencies are missing
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                TrainingArguments,
                pipeline,
            )
            from peft import LoraConfig, get_peft_model, TaskType
            from datasets import Dataset as HFDataset
        except ImportError as e:
            raise ImportError(
                f"Required ML dependencies not installed: {e}. "
                f"Run 'pip install torch transformers peft accelerate datasets'"
            )

        # Split dataset
        split_idx = int(len(self.dataset.rows) * 0.8)
        train_rows = self.dataset.rows[:split_idx]
        test_rows = self.dataset.rows[split_idx:]

        if not train_rows or not test_rows:
            # Fallback: use half for train, half for test
            split_idx = len(self.dataset.rows) // 2
            train_rows = self.dataset.rows[:split_idx]
            test_rows = self.dataset.rows[split_idx:]

        # Limit samples for CPU training
        max_train = min(self.settings.lora_max_samples, len(train_rows))
        train_rows = train_rows[:max_train]
        max_test = min(50, len(test_rows))
        test_rows = test_rows[:max_test]

        # Prepare label mapping
        unique_labels = sorted(set(r.label for r in train_rows))
        label_to_id = {lbl: i for i, lbl in enumerate(unique_labels)}
        id_to_label = {i: lbl for lbl, i in label_to_id.items()}

        # Load tokenizer and model
        model_id = self.settings.phi_2_model_id
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            use_fast=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.float32,  # CPU requires float32
            low_cpu_mem_usage=True,
        )

        # Freeze base model
        for param in self._model.parameters():
            param.requires_grad = False

        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.settings.lora_r,
            lora_alpha=self.settings.lora_alpha,
            lora_dropout=self.settings.lora_dropout,
            target_modules=["Wqkv"],  # phi-2 uses Wqkv, not LLaMA naming
        )

        self._model = get_peft_model(self._model, lora_config)
        self._model.train()

        # Tokenize training data
        train_texts = []
        for row in train_rows:
            train_texts.append(
                f"Classify: {row.text}\nLabel: {row.label}{self._tokenizer.eos_token}"
            )

        train_encodings = self._tokenizer(
            train_texts,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt",
        )

        # Create HuggingFace dataset
        hf_dataset = HFDataset.from_dict({
            "input_ids": train_encodings["input_ids"].tolist(),
            "attention_mask": train_encodings["attention_mask"].tolist(),
            "labels": train_encodings["input_ids"].tolist(),
        })

        # Training arguments (CPU-optimized)
        training_args = TrainingArguments(
            output_dir=os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "lora_checkpoints",
            ),
            per_device_train_batch_size=self.settings.lora_batch_size,
            num_train_epochs=self.settings.lora_max_epochs,
            learning_rate=self.settings.lora_learning_rate,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            use_cpu=True,
            dataloader_pin_memory=False,
            remove_unused_columns=False,
        )

        # Train
        from transformers import Trainer

        trainer = Trainer(
            model=self._model,
            args=training_args,
            train_dataset=hf_dataset,
        )

        train_start = time.time()
        trainer.train()
        self._training_time = time.time() - train_start

        # Evaluate on test set
        self._model.eval()
        pipe = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            device=-1,  # CPU
            max_new_tokens=10,
            do_sample=False,
        )

        predictions: List[str] = []
        for row in test_rows:
            prompt = f"Classify: {row.text}\nLabel:"
            output = pipe(prompt, num_return_sequences=1)[0]["generated_text"]
            # Extract label from generated text
            response = output[len(prompt):].strip().lower()
            predicted = self._extract_label_from_gen(response, unique_labels)
            predictions.append(predicted)

        return (
            predictions,
            f"LoRA fine-tuned on {len(train_rows)} samples, evaluated on {len(test_rows)} samples",
            0,
            0,
            0,
        )

    def _extract_label_from_gen(self, response: str, valid_labels: List[str]) -> str:
        """Extract label from generated text."""
        response = response.strip().lower()
        for label in valid_labels:
            if label.lower() == response:
                return label
        for label in valid_labels:
            if label.lower() in response:
                return label
        return valid_labels[0] if valid_labels else "unknown"