"""Diverse few-shot example selection using embedding similarity."""

from typing import Dict, List, Optional

import numpy as np

from src.data.loader import Dataset, DatasetRow


def select_few_shot_examples(
    dataset: Dataset,
    n: int = 8,
    embeddings: Optional[Dict[str, np.ndarray]] = None,
) -> List[DatasetRow]:
    """Select diverse few-shot examples from the dataset using stratified sampling.

    If embeddings are provided, uses cosine similarity to maximize diversity
    (picks examples that are most different from each other within each label group).
    Falls back to stratified random sampling if no embeddings are available.

    Args:
        dataset: The dataset to sample from.
        n: Number of examples to select (default 8).
        embeddings: Optional dict mapping text hash to embedding vector.

    Returns:
        A list of selected DatasetRow objects.
    """
    splits = dataset.split_by_label()
    n_labels = len(splits)

    if n_labels == 0:
        return []

    # Distribute examples across labels
    per_label = max(1, n // n_labels)
    selected: List[DatasetRow] = []

    for label in sorted(splits.keys()):
        label_rows = splits[label]
        if len(label_rows) <= per_label:
            selected.extend(label_rows)
        else:
            if embeddings:
                chosen = _diverse_sample(label_rows, per_label, embeddings)
            else:
                # Random stratified (deterministic via consistent seed)
                rng = np.random.RandomState(42)
                indices = rng.choice(len(label_rows), size=per_label, replace=False)
                chosen = [label_rows[i] for i in indices]
            selected.extend(chosen)

    # Trim to exactly n
    return selected[:n]


def _diverse_sample(
    rows: List[DatasetRow],
    n: int,
    embeddings: Dict[str, np.ndarray],
) -> List[DatasetRow]:
    """Select n diverse examples by maximizing pairwise embedding distance."""
    if len(rows) <= n:
        return rows

    # Get embeddings for rows that have them
    row_embeddings: List[tuple[int, np.ndarray]] = []
    for i, row in enumerate(rows):
        key = str(hash(row.text))
        emb = embeddings.get(key)
        if emb is not None:
            row_embeddings.append((i, emb))

    if len(row_embeddings) < n:
        # Not enough embeddings, fall back to first n rows
        return rows[:n]

    # Greedy diverse selection: pick first at random, then repeatedly pick
    # the item with max min-distance to already selected items.
    rng = np.random.RandomState(42)
    indices = [rng.randint(len(row_embeddings))]
    selected_indices = {indices[0]}

    while len(indices) < n:
        best_idx = -1
        best_min_dist = -1.0
        for i, (orig_idx, emb) in enumerate(row_embeddings):
            if i in selected_indices:
                continue
            min_dist = min(
                np.linalg.norm(emb - row_embeddings[j][1])
                for j in selected_indices
            )
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_idx = i
        if best_idx >= 0:
            indices.append(best_idx)
            selected_indices.add(best_idx)
        else:
            break

    return [rows[row_embeddings[i][0]] for i in indices]


def compute_text_embeddings(dataset: Dataset) -> Dict[str, np.ndarray]:
    """Compute embeddings for all texts in the dataset using sentence-transformers.

    Returns:
        Dict mapping text hash to embedding vector.
    """
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        texts = dataset.get_texts()
        embeddings = model.encode(texts, show_progress_bar=False)
        result: Dict[str, np.ndarray] = {}
        for i, text in enumerate(texts):
            result[str(hash(text))] = embeddings[i]
        return result
    except ImportError:
        return {}