"""Resolve Hugging Face model repos to local snapshot folders (local-first).

1. If the model is already in the local cache, use it directly (no network access).
2. Only if it is missing from the cache, download it from Hugging Face.
3. If that download fails, raise ``ModelNotAvailableError`` explaining that an initial
   download is required.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from huggingface_hub import snapshot_download

_WEIGHT_SUFFIXES = (".safetensors", ".npz", ".bin")


class ModelNotAvailableError(RuntimeError):
    """A model is neither cached locally nor downloadable right now."""


def _cached_snapshot(repo_id: str) -> str | None:
    """Return the cached snapshot folder if it looks complete, else None (no network)."""
    try:
        folder = Path(snapshot_download(repo_id, local_files_only=True))
    except Exception:
        return None
    has_config = (folder / "config.json").exists()
    has_weights = any(p.suffix in _WEIGHT_SUFFIXES for p in folder.iterdir())
    return str(folder) if has_config and has_weights else None


@lru_cache(maxsize=None)
def resolve_model(repo_id: str) -> str:
    """Return a local folder containing ``repo_id``, downloading it only if not cached."""
    cached = _cached_snapshot(repo_id)
    if cached is not None:
        return cached
    try:
        return snapshot_download(repo_id)
    except Exception as e:
        raise ModelNotAvailableError(
            f"Model '{repo_id}' is not cached locally and could not be downloaded "
            f"({type(e).__name__}). An initial download is required: connect to the "
            "internet once and run the app again. After that, everything runs offline."
        ) from e
