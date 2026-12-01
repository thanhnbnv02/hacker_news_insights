"""ID-keyed MiniLM title embeddings backed by a single ``.npz`` cache file."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


def _encode_titles(
    titles: Sequence[str],
    *,
    encoder: Any | None,
    batch_size: int,
) -> np.ndarray:
    """Encode titles with MiniLM and L2-normalize each vector."""
    if encoder is None:
        # Imported lazily: it loads torch, which breaks LightGBM if loaded first.
        from sentence_transformers import (
            SentenceTransformer,
        )  # pylint: disable=import-outside-toplevel

        encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    vectors = np.asarray(
        encoder.encode(
            list(titles),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    expected_shape = (len(titles), EMBEDDING_DIMENSION)
    if vectors.shape != expected_shape:
        raise ValueError(
            f"encoder returned shape {vectors.shape}; expected {expected_shape}"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("encoder returned non-finite embeddings")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=vectors, where=norms > 0)


def title_embeddings_by_id(
    data: pd.DataFrame,
    cache_path: str | Path,
    *,
    ids: Sequence[object] | pd.Series | None = None,
    encoder: Any | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Load or create normalized MiniLM vectors and return them in ``ids`` order.

    The cache is one ``.npz`` holding ``vectors``, their ``ids`` and the model
    name. It is keyed by story ID only, so it assumes titles never change:
    delete the file to rebuild it. New IDs are encoded and appended, and lookup
    is always by ID, never by row position. IDs must be ``str`` or ``int``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    missing = {"id", "title"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing embedding input columns: {sorted(missing)}")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    cache_path = Path(cache_path)
    if cache_path.suffix != ".npz":
        raise ValueError("cache_path must end with .npz")
    if data["id"].isna().any():
        raise ValueError("id cannot contain missing values")
    data_ids = data["id"].astype(str)
    if data_ids.duplicated().any():
        raise ValueError("id values must be unique in embedding input data")

    if ids is None:
        requested = data_ids.tolist()
    else:
        if pd.isna(list(ids)).any():
            raise ValueError("requested IDs cannot contain missing values")
        requested = [str(story_id) for story_id in ids]
    title_by_id = dict(zip(data_ids, data["title"].fillna("").astype(str)))
    absent = sorted(set(requested) - title_by_id.keys())
    if absent:
        raise KeyError(
            f"requested IDs are absent from embedding input data: {absent[:5]}"
        )

    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache["model"]) != EMBEDDING_MODEL_NAME:
                raise ValueError("embedding cache was created with a different model")
            cached_ids, cached_vectors = cache["ids"], cache["vectors"]
        if cached_vectors.shape != (len(cached_ids), EMBEDDING_DIMENSION):
            raise ValueError("embedding cache dimensions do not match its ID order")
    else:
        cached_ids = np.array([], dtype=str)
        cached_vectors = np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
    position = {story_id: i for i, story_id in enumerate(cached_ids.tolist())}
    if len(position) != len(cached_ids):
        raise ValueError("embedding cache contains duplicate IDs")

    new_ids = [i for i in dict.fromkeys(requested) if i not in position]
    if new_ids:
        new_vectors = _encode_titles(
            [title_by_id[story_id] for story_id in new_ids],
            encoder=encoder,
            batch_size=batch_size,
        )
        cached_ids = np.concatenate([cached_ids, np.array(new_ids, dtype=str)])
        cached_vectors = np.vstack([cached_vectors, new_vectors])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f".{cache_path.stem}.tmp.npz")
        np.savez(
            tmp_path,
            vectors=cached_vectors,
            ids=cached_ids,
            model=EMBEDDING_MODEL_NAME,
        )
        os.replace(tmp_path, cache_path)
        position = {story_id: i for i, story_id in enumerate(cached_ids.tolist())}

    return cached_vectors[[position[story_id] for story_id in requested]]


def append_title_embeddings(
    matrix: Any,
    data: pd.DataFrame,
    row_ids: Sequence[object] | pd.Series,
    cache_path: str | Path,
    *,
    encoder: Any | None = None,
    batch_size: int = 256,
) -> csr_matrix:
    """Append ID-aligned cached MiniLM vectors to a dense or sparse model matrix."""
    if matrix.shape[0] != len(row_ids):
        raise ValueError("row_ids must contain one ID for each matrix row")
    vectors = title_embeddings_by_id(
        data, cache_path, ids=row_ids, encoder=encoder, batch_size=batch_size
    )
    return hstack((matrix, vectors), format="csr", dtype=np.float32)
