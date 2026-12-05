"""Read and write the serving files, in a local folder or a Cloud Storage bucket.

``SERVING_URI`` picks the place: a folder (default ``raw_data/serving``,
relative to the working directory) or an fsspec URL such as
``gs://<bucket>/serving``. Files are named by their file name only, for example
``stories.parquet``.
"""

import os
from pathlib import Path

import fsspec
import pandas as pd
from fsspec.implementations.local import LocalFileSystem

SERVING_URI = os.environ.get("SERVING_URI", "raw_data/serving")


def _locate(name: str) -> tuple[fsspec.AbstractFileSystem, str]:
    """Return the filesystem of ``SERVING_URI`` and the path of ``name`` on it."""
    fs, root = fsspec.core.url_to_fs(SERVING_URI)
    return fs, f"{root.rstrip('/')}/{name}"


def exists(name: str) -> bool:
    """Return whether the serving file ``name`` exists."""
    fs, path = _locate(name)
    return fs.exists(path)


def read_parquet(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read the serving file ``name``, only ``columns`` if given."""
    fs, path = _locate(name)
    return pd.read_parquet(path, columns=columns, filesystem=fs)


def write_parquet(frame: pd.DataFrame, name: str) -> None:
    """Replace the serving file ``name`` with ``frame``, so readers see the old or the new file, never half of one.

    Locally that is a temp file renamed over the target. On Cloud Storage one
    upload replaces the object whole; a rename there is a copy and a delete,
    which isn't atomic, so it is avoided.
    """
    fs, path = _locate(name)
    if isinstance(fs, LocalFileSystem):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(target)
        return
    with fs.open(path, "wb") as file:
        frame.to_parquet(file, index=False)


def version_key(name: str) -> str:
    """Return a key for the serving file ``name`` that changes whenever the file is rewritten.

    It hashes the file's metadata (mtime and inode locally, the object
    generation on Cloud Storage).
    """
    fs, path = _locate(name)
    # gcsfs can answer from a cached listing of the folder, which would hide a new version.
    fs.invalidate_cache(path)
    return fs.ukey(path)
