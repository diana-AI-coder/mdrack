"""Settings model for MDRack configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MarkdownSettings:
    include: list[str] = field(default_factory=lambda: ["**/*.md"])
    exclude: list[str] = field(
        default_factory=lambda: [".git/**", ".mdrack/**", ".venv/**", "node_modules/**"]
    )
    encoding: str = "utf-8"


@dataclass(frozen=True)
class ChunkingSettings:
    heading_levels: list[int] = field(default_factory=lambda: [2, 3, 4])
    soft_min_chars: int = 900
    target_chars: int = 3200
    soft_max_chars: int = 5000
    hard_max_chars: int = 8000
    overlap_chars: int = 250
    preserve_code_blocks: bool = True
    preserve_mermaid_blocks: bool = True
    preserve_tables: bool = True


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str = "lmstudio"
    base_url: str = "http://localhost:1234/v1"
    model: str = "qwen3-embedding-0.6b"
    dimensions: int = 1024
    batch_size: int = 16
    timeout_seconds: int = 120
    embedding_text_version: str = "v1"
    query_instruction: str = (
        "Given a question from an AI coding agent, retrieve relevant "
        "Markdown passages, project instructions, architecture notes, "
        "workflow rules, implementation details, and verification criteria."
    )


@dataclass(frozen=True)
class SearchSettings:
    default_mode: str = "hybrid"
    default_limit: int = 8
    semantic_candidates: int = 30
    text_candidates: int = 30
    rrf_k: int = 60
    semantic_weight: float = 0.70
    text_weight: float = 0.30


@dataclass(frozen=True)
class OutputSettings:
    default_format: str = "json"


@dataclass(frozen=True)
class Settings:
    root: Path
    index_dir: Path
    config_path: Path
    db_path: Path
    markdown: MarkdownSettings = field(default_factory=MarkdownSettings)
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    search: SearchSettings = field(default_factory=SearchSettings)
    output: OutputSettings = field(default_factory=OutputSettings)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge override into base, returning a new dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides."""
    env_map: dict[str, tuple[str, type]] = {
        "MDRACK_ROOT": ("root", str),
        "MDRACK_DB_PATH": ("db_path", str),
        "MDRACK_LMSTUDIO_BASE_URL": ("embedding.base_url", str),
        "MDRACK_LMSTUDIO_MODEL": ("embedding.model", str),
        "MDRACK_EMBEDDING_DIMENSIONS": ("embedding.dimensions", int),
    }

    for env_key, (path, cast_type) in env_map.items():
        value = os.environ.get(env_key)
        if value is not None:
            parts = path.split(".")
            target = data
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = cast_type(value)

    return data


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    """Safely get a nested dict section, returning empty dict if missing."""
    val = data.get(key)
    return val if isinstance(val, dict) else {}


def _build_settings(data: dict[str, Any], root: Path) -> Settings:
    """Build Settings from merged config data."""
    md = _section(data, "markdown")
    ck = _section(data, "chunking")
    em = _section(data, "embedding")
    sr = _section(data, "search")
    out = _section(data, "output")

    index_dir = root / ".mdrack"

    return Settings(
        root=root,
        index_dir=index_dir,
        config_path=index_dir / "config.toml",
        db_path=index_dir / "index.sqlite",
        markdown=MarkdownSettings(
            include=md.get("include", ["**/*.md"]),
            exclude=md.get("exclude", [".git/**", ".mdrack/**", ".venv/**", "node_modules/**"]),
            encoding=md.get("encoding", "utf-8"),
        ),
        chunking=ChunkingSettings(
            heading_levels=ck.get("heading_levels", [2, 3, 4]),
            soft_min_chars=ck.get("soft_min_chars", 900),
            target_chars=ck.get("target_chars", 3200),
            soft_max_chars=ck.get("soft_max_chars", 5000),
            hard_max_chars=ck.get("hard_max_chars", 8000),
            overlap_chars=ck.get("overlap_chars", 250),
            preserve_code_blocks=ck.get("preserve_code_blocks", True),
            preserve_mermaid_blocks=ck.get("preserve_mermaid_blocks", True),
            preserve_tables=ck.get("preserve_tables", True),
        ),
        embedding=EmbeddingSettings(
            provider=em.get("provider", "lmstudio"),
            base_url=em.get("base_url", "http://localhost:1234/v1"),
            model=em.get("model", "qwen3-embedding-0.6b"),
            dimensions=em.get("dimensions", 1024),
            batch_size=em.get("batch_size", 16),
            timeout_seconds=em.get("timeout_seconds", 120),
            embedding_text_version=em.get("embedding_text_version", "v1"),
            query_instruction=em.get(
                "query_instruction",
                "Given a question from an AI coding agent, retrieve relevant "
                "Markdown passages, project instructions, architecture notes.",
            ),
        ),
        search=SearchSettings(
            default_mode=sr.get("default_mode", "hybrid"),
            default_limit=sr.get("default_limit", 8),
            semantic_candidates=sr.get("semantic_candidates", 30),
            text_candidates=sr.get("text_candidates", 30),
            rrf_k=sr.get("rrf_k", 60),
            semantic_weight=sr.get("semantic_weight", 0.70),
            text_weight=sr.get("text_weight", 0.30),
        ),
        output=OutputSettings(
            default_format=out.get("default_format", "json"),
        ),
    )


def load_settings(
    root: Path | str = Path("."),
    config_path: Path | str | None = None,
    db_path: Path | str | None = None,
    global_mode: bool = False,
) -> Settings:
    """Load settings from defaults + config file + env overrides + CLI overrides.

    Precedence: CLI flags > env vars > config file > defaults.

    Global mode: when global_mode=True or MDRACK_GLOBAL=1,
    index is stored in ~/.mdrack/ instead of project .mdrack/.
    """
    root = Path(root).resolve()

    # Check for global mode via env
    if os.environ.get("MDRACK_GLOBAL", "0") == "1":
        global_mode = True

    if global_mode:
        index_dir = Path.home() / ".mdrack"
        index_dir.mkdir(parents=True, exist_ok=True)
    else:
        index_dir = root / ".mdrack"

    data: dict[str, Any] = {"root": str(root)}

    # Try loading config file: global first, then project-local
    if global_mode:
        cfg_path = Path(config_path) if config_path else index_dir / "config.toml"
    else:
        cfg_path = Path(config_path) if config_path else root / ".mdrack" / "config.toml"

    if cfg_path.exists():
        import tomllib

        with open(cfg_path, "rb") as f:
            file_data = tomllib.load(f)
        data = _deep_merge(data, file_data)

    # Apply env overrides
    data = _apply_env_overrides(data)

    # Override root
    data["root"] = str(root)

    settings = _build_settings(data, root)

    # Override index_dir for global mode
    if global_mode:
        settings = Settings(
            root=settings.root,
            index_dir=index_dir,
            config_path=index_dir / "config.toml",
            db_path=index_dir / "index.sqlite",
            markdown=settings.markdown,
            chunking=settings.chunking,
            embedding=settings.embedding,
            search=settings.search,
            output=settings.output,
        )

    # CLI db_path override
    if db_path is not None:
        return Settings(
            root=settings.root,
            index_dir=settings.index_dir,
            config_path=settings.config_path,
            db_path=Path(db_path).resolve(),
            markdown=settings.markdown,
            chunking=settings.chunking,
            embedding=settings.embedding,
            search=settings.search,
            output=settings.output,
        )

    return settings
