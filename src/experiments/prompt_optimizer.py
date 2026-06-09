"""Prompt optimizer experiment: iterative prompt refinement via Claude."""

import time
from typing import List, Tuple

from src.config import get_settings
from src.data.loader import Dataset

from src.experiments.base import BaseExperiment
from src.experiments.zero_shot import ZeroShotExperiment


class PromptOptimizerExperiment(BaseExperiment):
    """Iterative prompt optimization experiment.

    Starts with an initial prompt, evaluates it on a held-out set,
    asks Claude to refine the prompt, and repeats for up to N rounds.
    The best-performing prompt is used for final evaluation.
    """

    def __init__(self, dataset: Dataset, task_description: str):
        super().__init__(dataset, task_description)
        self.settings = get_settings()
        self._zero_shot = ZeroShotExperiment(dataset, task_description)

    def get_name(self) -> str:
        return "Optimized Prompt"

    async def _execute(self) -> Tuple[List[str], str, int, int, int]:
        """Run prompt optimization with iterative refinement.

        Returns:
            Tuple of (predictions, raw_output, input_tokens, output_tokens, num_api_calls).
        """
        # Split dataset: 70% train (for refinement eval), 30% test (for final eval)
        split_idx = int(len(self.dataset.rows) * 0.7)
        train_rows = self.dataset.rows[:split_idx]
        test_rows = self.dataset.rows[split_idx:]

        if not train_rows:
            train_rows = self.dataset.rows
            test_rows = self.dataset.rows

        label_names = ", ".join(self.dataset.labels)
        num_rounds = self.settings.prompt_optimization_rounds
        total_input_tokens = 0
        total_output_tokens = 0

        # Initial prompt
        current_prompt = (
            f"You are a text classifier. Given a text, classify it into exactly one of the following "
            f"labels: {label_names}.\n\n"
            f"Task: {self.task_description}\n\n"
            f"Respond with ONLY the label name, nothing else."
        )

        best_prompt = current_prompt
        best_accuracy = 0.0

        for round_num in range(num_rounds):
            # Evaluate current prompt on train set
            correct = 0
            total = min(len(train_rows), 20)  # Use subset for speed

            for row in train_rows[:total]:
                user_prompt = f"Text: {row.text}\n\nLabel:"

                content, prompt_tokens, completion_tokens = await self._zero_shot._call_claude(
                    messages=[{"role": "user", "content": user_prompt}],
                    system=current_prompt,
                )

                label = content.strip().lower()
                predicted = ZeroShotExperiment._extract_label(label, self.dataset.labels)
                if predicted == row.label:
                    correct += 1

                total_input_tokens += prompt_tokens
                total_output_tokens += completion_tokens

            accuracy = correct / total if total > 0 else 0.0

            # Track best prompt
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_prompt = current_prompt

            # Refine prompt via Claude (unless last round)
            if round_num < num_rounds - 1:
                refinement_prompt = (
                    f"I am trying to classify text into these labels: {label_names}.\n\n"
                    f"My current instruction prompt is:\n\n---\n{current_prompt}\n---\n\n"
                    f"With this prompt, I got {correct}/{total} correct ({accuracy:.1%} accuracy).\n\n"
                    f"Please suggest an improved version of this instruction prompt that would "
                    f"get better classification accuracy. Make it more specific, add edge case "
                    f"handling, and clarify what each label means. Output ONLY the improved prompt, "
                    f"no explanation."
                )

                content, prompt_tokens, completion_tokens = await self._zero_shot._call_claude(
                    messages=[{"role": "user", "content": refinement_prompt}],
                )

                current_prompt = content.strip()
                total_input_tokens += prompt_tokens
                total_output_tokens += completion_tokens

        # Final evaluation with best prompt on test set
        predictions: List[str] = []
        for row in test_rows:
            user_prompt = f"Text: {row.text}\n\nLabel:"

            content, prompt_tokens, completion_tokens = await self._zero_shot._call_claude(
                messages=[{"role": "user", "content": user_prompt}],
                system=best_prompt,
            )

            label = content.strip().lower()
            predicted = ZeroShotExperiment._extract_label(label, self.dataset.labels)
            predictions.append(predicted)

            total_input_tokens += prompt_tokens
            total_output_tokens += completion_tokens

        return (
            predictions,
            best_prompt,
            total_input_tokens,
            total_output_tokens,
            len(test_rows) + (num_rounds * min(len(train_rows), 20)),
        )
