"""Check that forbidden ML/vector dependencies are not installed.

Run: uv run python scripts/check_no_forbidden_deps.py
"""

from __future__ import annotations

import sys
from importlib.metadata import packages_distributions

FORBIDDEN: set[str] = {
    # Direct model loading
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "sentence-transformers",
    "accelerate",
    "safetensors",
    "tokenizers",
    "huggingface-hub",
    # Specialized vector databases
    "qdrant-client",
    "chromadb",
    "lancedb",
    "weaviate-client",
    "pinecone-client",
    "milvus",
    # Local model execution
    "llama-cpp-python",
    "ctransformers",
    "auto-gptq",
    "awq",
    "exllamav2",
}


def main() -> int:
    installed = packages_distributions()
    found = FORBIDDEN & set(installed.keys())

    if found:
        print("FORBIDDEN DEPENDENCIES DETECTED:")
        for pkg in sorted(found):
            versions = installed[pkg]
            print(f"  {pkg} ({', '.join(versions)})")
        print()
        print("These packages must not be in the project.")
        print("All embeddings must go through LM Studio HTTP API.")
        return 1

    print("OK: No forbidden dependencies detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
