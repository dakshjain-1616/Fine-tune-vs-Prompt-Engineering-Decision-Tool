"""Few-shot experiment: uses sampler to pick diverse examples for Claude."""

from typing import List, Tuple

from src.config import get_settings
from src.data.loader import Dataset
from src.data.sampler import select_few_shot_examples

from src.experiments.base import BaseExperiment
from src.experiments.zero_shot import ZeroShotExperiment


class FewShotExperiment(BaseExperiment):
    """Few-shot experiment using Claude via OpenRouter with diverse example selection.

    Uses the sampler to pick 5-10 diverse examples from the dataset and
    includes them in the prompt to guide the model's classification.
    """

    def __init__(self, dataset: Dataset, task_description: str):
        super().__init__(dataset, task_description)
        self.settings = get_settings()
        self._zero_shot = ZeroShotExperiment(dataset, task_description)

    def get_name(self) -> str:
        return "Few-Shot"

    async def _execute(self) -> Tuple[List[str], str, int, int, int]:
        """Run few-shot classification via OpenRouter.

        Returns:
            Tuple of (predictions, raw_output, input_tokens, output_tokens, num_api_calls).
        """
        texts = self.dataset.get_texts()
        label_names = ", ".join(self.dataset.labels)
        predictions: List[str] = []
        total_input_tokens = 0
        total_output_tokens = 0

        # Select diverse few-shot examples
        n_examples = self.settings.few_shot_example_count
        examples = select_few_shot_examples(self.dataset, n=n_examples)

        # Build example block for the prompt
        example_lines: List[str] = []
        for ex in examples:
            example_lines.append(f"Text: {ex.text}")
            example_lines.append(f"Label: {ex.label}")
            example_lines.append("")

        examples_text = "\n".join(example_lines)

        system_prompt = (
            f"You are a text classifier. Given a text, classify it into exactly one of the following "
            f"labels: {label_names}\n\n"
            f"Task: {self.task_description}\n\n"
            f"Here are some examples of how to classify:\n\n"
            f"{examples_text}\n"
            f"Now classify the following text. Respond with ONLY the label name, nothing else."
        )

        user_prompt_template = "Text: {text}\n\nLabel:"

        for text in texts:
            user_prompt = user_prompt_template.format(text=text)

            content, prompt_tokens, completion_tokens = await self._zero_shot._call_claude(
                messages=[{"role": "user", "content": user_prompt}],
                system=system_prompt,
            )

            label = content.strip().lower()
            best_label = ZeroShotExperiment._extract_label(label, self.dataset.labels)
            predictions.append(best_label)

            total_input_tokens += prompt_tokens
            total_output_tokens += completion_tokens

        return (
            predictions,
            str(predictions),
            total_input_tokens,
            total_output_tokens,
            len(texts),
        )
