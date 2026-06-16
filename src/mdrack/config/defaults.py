"""Default configuration values for MDRack."""

from __future__ import annotations

DEFAULTS: dict[str, object] = {
    "root": ".",
    "markdown": {
        "include": ["**/*.md"],
        "exclude": [".git/**", ".mdrack/**", ".venv/**", "node_modules/**"],
        "encoding": "utf-8",
    },
    "chunking": {
        "heading_levels": [2, 3, 4],
        "soft_min_chars": 900,
        "target_chars": 3200,
        "soft_max_chars": 5000,
        "hard_max_chars": 8000,
        "overlap_chars": 250,
        "preserve_code_blocks": True,
        "preserve_mermaid_blocks": True,
        "preserve_tables": True,
    },
    "embedding": {
        "provider": "lmstudio",
        "base_url": "http://localhost:1234/v1",
        "model": "qwen3-embedding-0.6b",
        "dimensions": 1024,
        "batch_size": 16,
        "timeout_seconds": 120,
        "embedding_text_version": "v1",
        "query_instruction": (
            "Given a question from an AI coding agent, retrieve relevant "
            "Markdown passages, project instructions, architecture notes, "
            "workflow rules, implementation details, and verification criteria."
        ),
    },
    "search": {
        "default_mode": "hybrid",
        "default_limit": 8,
        "semantic_candidates": 30,
        "text_candidates": 30,
        "rrf_k": 60,
        "semantic_weight": 0.70,
        "text_weight": 0.30,
    },
    "output": {
        "default_format": "json",
    },
}
