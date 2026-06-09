"""Tests for the data loader and sampler modules."""

import json
import os
import tempfile

import pytest

from src.data.loader import Dataset, DatasetRow, load_dataset, validate_dataset
from src.data.sampler import select_few_shot_examples


class TestDataLoader:
    """Tests for dataset loading functionality."""

    def test_load_csv(self, sample_csv_path):
        """Test loading a CSV dataset."""
        dataset = load_dataset(sample_csv_path)
        assert dataset.size == 5
        assert dataset.num_labels == 3
        assert "positive" in dataset.labels
        assert "negative" in dataset.labels
        assert "neutral" in dataset.labels
        assert dataset.label_counts["positive"] >= 2

    def test_load_jsonl(self, sample_jsonl_path):
        """Test loading a JSONL dataset."""
        dataset = load_dataset(sample_jsonl_path)
        assert dataset.size == 3
        assert dataset.num_labels == 3
        assert dataset.file_path == sample_jsonl_path

    def test_load_nonexistent_file(self):
        """Test loading a nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_dataset("/nonexistent/path.csv")

    def test_load_unsupported_format(self):
        """Test loading an unsupported format raises ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            with pytest.raises(ValueError, match="Unsupported file format"):
                load_dataset(f.name)

    def test_load_csv_missing_columns(self):
        """Test loading CSV with missing required columns."""
        content = "wrong_col,other_col\nvalue1,value2\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            with pytest.raises(ValueError, match="Text column 'text' not found"):
                load_dataset(path)
        finally:
            os.unlink(path)

    def test_empty_csv(self):
        """Test loading an empty CSV raises ValueError."""
        content = "text,label\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            with pytest.raises(ValueError, match="no valid rows"):
                load_dataset(path)
        finally:
            os.unlink(path)

    def test_custom_column_names(self):
        """Test loading CSV with custom column names."""
        content = "sentence,sentiment\nGood job!,positive\nBad job!,negative\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            dataset = load_dataset(path, text_column="sentence", label_column="sentiment")
            assert dataset.size == 2
            assert dataset.get_texts() == ["Good job!", "Bad job!"]
            assert dataset.get_labels() == ["positive", "negative"]
        finally:
            os.unlink(path)

    def test_get_texts_and_labels(self, sample_dataset):
        """Test accessing texts and labels from dataset."""
        assert len(sample_dataset.get_texts()) == 10
        assert len(sample_dataset.get_labels()) == 10
        assert "positive" in sample_dataset.get_labels()

    def test_split_by_label(self, sample_dataset):
        """Test splitting dataset by label."""
        splits = sample_dataset.split_by_label()
        assert set(splits.keys()) == {"positive", "negative", "neutral"}
        assert len(splits["positive"]) == 4
        assert len(splits["negative"]) == 3
        assert len(splits["neutral"]) == 3


class TestValidateDataset:
    """Tests for dataset validation."""

    def test_valid_dataset(self, sample_dataset):
        """Test valid dataset returns no issues."""
        issues = validate_dataset(sample_dataset)
        assert len(issues) == 0

    def test_empty_dataset(self):
        """Test empty dataset."""
        empty = Dataset(rows=[], labels=[], label_counts={}, file_path="test.csv")
        issues = validate_dataset(empty, min_rows=1)
        assert "empty" in issues[0].lower()

    def test_single_label(self):
        """Test dataset with only one label."""
        rows = [
            DatasetRow(text="Great!", label="positive"),
            DatasetRow(text="Nice!", label="positive"),
        ]
        dataset = Dataset(
            rows=rows,
            labels=["positive"],
            label_counts={"positive": 2},
            file_path="test.csv",
        )
        issues = validate_dataset(dataset)
        assert any("only 1 label" in issue for issue in issues)

    def test_min_rows(self):
        """Test minimum rows validation."""
        dataset = Dataset(
            rows=[DatasetRow(text="Hello", label="a")],
            labels=["a"],
            label_counts={"a": 1},
            file_path="test.csv",
        )
        issues = validate_dataset(dataset, min_rows=5)
        assert any("minimum" in issue for issue in issues)


class TestSampler:
    """Tests for few-shot example sampling."""

    def test_select_examples(self, sample_dataset):
        """Test selecting few-shot examples."""
        examples = select_few_shot_examples(sample_dataset, n=6)
        assert len(examples) == 6
        # Should have examples from multiple labels
        selected_labels = [e.label for e in examples]
        assert len(set(selected_labels)) >= 2

    def test_select_more_than_available(self, sample_dataset):
        """Test selecting more examples than available."""
        examples = select_few_shot_examples(sample_dataset, n=100)
        assert len(examples) <= sample_dataset.size

    def test_select_zero(self):
        """Test selecting 0 examples from empty dataset."""
        empty = Dataset(rows=[], labels=[], label_counts={}, file_path="test.csv")
        examples = select_few_shot_examples(empty, n=5)
        assert len(examples) == 0

    def test_select_one_per_label(self, sample_dataset):
        """Test selecting minimum examples."""
        examples = select_few_shot_examples(sample_dataset, n=3)
        assert len(examples) == 3