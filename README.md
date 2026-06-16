# MDRack

Local Markdown knowledge rack for AI agents.

## What it does

MDRack indexes Markdown files, stores metadata, full-text search, and vector
embeddings in SQLite, and exposes JSON-first CLI commands for search and
retrieval.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- [LM Studio](https://lmstudio.ai/) running locally for semantic search

## Quick start

```bash
# Install dependencies
uv sync

# Check CLI help
uv run mdrack --help

# Initialize a knowledge store
uv run mdrack init --root .

# Index Markdown files
uv run mdrack scan --root .

# Search
uv run mdrack search "query" --mode text --json
```

## Constraints

- SQLite is the only persistent database
- All embeddings go through LM Studio HTTP API
- No GUI, no web server, no MCP server
- JSON is the default output format
