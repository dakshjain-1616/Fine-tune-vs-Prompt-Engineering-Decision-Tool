"""Dataset loading and validation for the decision tool."""

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DatasetRow:
    """A single row from the dataset."""

    text: str
    label: str
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class Dataset:
    """A loaded and validated dataset."""

    rows: List[DatasetRow]
    labels: List[str]
    label_counts: Dict[str, int]
    file_path: str

    @property
    def size(self) -> int:
        return len(self.rows)

    @property
    def num_labels(self) -> int:
        return len(self.labels)

    def get_texts(self) -> List[str]:
        return [r.text for r in self.rows]

    def get_labels(self) -> List[str]:
        return [r.label for r in self.rows]

    def split_by_label(self) -> Dict[str, List[DatasetRow]]:
        """Split rows by label for stratified sampling."""
        splits: Dict[str, List[DatasetRow]] = {}
        for row in self.rows:
            splits.setdefault(row.label, []).append(row)
        return splits


def load_dataset(file_path: str, text_column: str = "text", label_column: str = "label") -> Dataset:
    """Load a dataset from a CSV or JSONL file.

    Args:
        file_path: Path to the dataset file (.csv or .jsonl).
        text_column: Name of the column containing the input text.
        label_column: Name of the column containing the label.

    Returns:
        A Dataset object with validated rows.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is unsupported or columns are missing.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":
        return _load_csv(file_path, text_column, label_column)
    elif ext == ".jsonl":
        return _load_jsonl(file_path, text_column, label_column)
    else:
        raise ValueError(f"Unsupported file format: '{ext}'. Use .csv or .jsonl.")


def _load_csv(file_path: str, text_column: str, label_column: str) -> Dataset:
    """Load a CSV dataset."""
    rows: List[DatasetRow] = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV file has no header row.")

        if text_column not in reader.fieldnames:
            raise ValueError(
                f"Text column '{text_column}' not found. Available columns: {reader.fieldnames}"
            )
        if label_column not in reader.fieldnames:
            raise ValueError(
                f"Label column '{label_column}' not found. Available columns: {reader.fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):
            text = row[text_column].strip()
            label = row[label_column].strip()
            if not text:
                continue  # skip empty text rows
            metadata = {k: v for k, v in row.items() if k not in (text_column, label_column)}
            rows.append(DatasetRow(text=text, label=label, metadata=metadata))

    return _build_dataset(rows, file_path)


def _load_jsonl(file_path: str, text_column: str, label_column: str) -> Dataset:
    """Load a JSONL dataset."""
    rows: List[DatasetRow] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if text_column not in record:
                raise ValueError(
                    f"Line {line_num}: Text column '{text_column}' not found in record."
                )
            if label_column not in record:
                raise ValueError(
                    f"Line {line_num}: Label column '{label_column}' not found in record."
                )
            text = record[text_column].strip()
            label = record[label_column].strip()
            if not text:
                continue
            metadata = {k: str(v) for k, v in record.items() if k not in (text_column, label_column)}
            rows.append(DatasetRow(text=text, label=label, metadata=metadata))

    return _build_dataset(rows, file_path)


def _build_dataset(rows: List[DatasetRow], file_path: str) -> Dataset:
    """Build a Dataset from parsed rows, computing label distribution."""
    if not rows:
        raise ValueError("Dataset contains no valid rows after loading.")

    label_counts: Dict[str, int] = {}
    for row in rows:
        label_counts[row.label] = label_counts.get(row.label, 0) + 1

    labels = sorted(label_counts.keys())
    return Dataset(rows=rows, labels=labels, label_counts=label_counts, file_path=file_path)


def validate_dataset(dataset: Dataset, min_rows: int = 1) -> List[str]:
    """Validate a dataset and return a list of issues (empty if valid).

    Args:
        dataset: The dataset to validate.
        min_rows: Minimum number of rows required.

    Returns:
        A list of issue descriptions. Empty list means the dataset is valid.
    """
    issues: List[str] = []

    if dataset.size == 0:
        issues.append("Dataset is empty.")
        return issues

    if dataset.size < min_rows:
        issues.append(f"Dataset has {dataset.size} rows, minimum required is {min_rows}.")

    if dataset.num_labels < 2:
        issues.append(
            f"Dataset has only {dataset.num_labels} label(s). At least 2 labels are required for classification."
        )

    # Check for very short texts
    short_texts = sum(1 for r in dataset.rows if len(r.text.split()) < 3)
    if short_texts > 0.5 * dataset.size:
        issues.append(
            f"{short_texts}/{dataset.size} rows have very short text (<3 words)."
        )

    return issues