"""Populate and verify the immutable Qwen snapshot consumed by offline jobs."""
from pathlib import Path

from huggingface_hub import snapshot_download

from cascade.provenance import QWEN, model_fingerprint, require_pinned_source


if __name__ == "__main__":
    path = Path(snapshot_download(
        QWEN["repo"], revision=QWEN["revision"], allow_patterns=list(QWEN["sha256"])
    ))
    require_pinned_source(path, model_fingerprint(path))
    print("Cached", QWEN["repo"], QWEN["revision"])
