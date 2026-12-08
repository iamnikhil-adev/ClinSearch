"""Download pinned Hugging Face model weights into the image's HF cache at build time.

Baking the weights into the image means the first search request does not stall on a
~900 MB download, and the container keeps working if the Hugging Face Hub is unreachable.

Usage:
    python docker/preload_models.py            # MedCPT query encoder + cross-encoder
    python docker/preload_models.py --with-generator   # also Qwen2.5-1.5B-Instruct (~3 GB)
"""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

from clinsearch.data.embeddings.models import EmbeddingConfig
from clinsearch.generation.hf_provider import DEFAULT_QWEN_MODEL_ID, DEFAULT_QWEN_REVISION
from clinsearch.reranking.models import RerankerConfig

# Only the files transformers needs to load weights and tokenizers.
_ALLOW_PATTERNS = ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-generator",
        action="store_true",
        help="Also download the Qwen2.5-1.5B-Instruct generator used by real answer mode.",
    )
    args = parser.parse_args()

    embedding = EmbeddingConfig()
    reranker = RerankerConfig()
    targets = [
        (embedding.query_model_id, embedding.query_model_revision),
        (reranker.model_id, reranker.model_revision),
    ]
    if args.with_generator:
        targets.append((DEFAULT_QWEN_MODEL_ID, DEFAULT_QWEN_REVISION))

    for repo_id, revision in targets:
        print(f"Downloading {repo_id}@{revision[:12]} ...", flush=True)
        snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=_ALLOW_PATTERNS)
    print("Model preload complete.", flush=True)


if __name__ == "__main__":
    main()
