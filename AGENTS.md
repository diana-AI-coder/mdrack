# AGENTS.md — Project Agent Rules

## Project Overview

MDRack is a local command-line Markdown knowledge rack for AI agents.

It indexes Markdown files, stores metadata, FTS, and vectors in SQLite,
creates embeddings through LM Studio only, and exposes JSON-first CLI
commands for search and retrieval.

Python package manager: **uv** — always use `uv run`, `uv sync`, `uv run pytest`.

---

## Strict Constraints

- **No GUI.** No web server. No MCP server in MVP.
- **No Qdrant, LanceDB, Chroma, or any specialized vector database.**
- **No `torch`, `transformers`, `sentence-transformers`.**
- **No local model loading from Python.** All embedding calls go through LM Studio HTTP API.
- **SQLite is the only persistent database.** `sqlite-vec` is allowed as an SQLite extension.
- CLI-only interface. Default output is JSON.

---

## Mode Awareness

OpenCode sends a **system reminder** at the top of every message. It explicitly
states the current mode:

| System reminder says | Mode | Behaviour |
|---|---|---|
| `Plan mode ACTIVE` / `READ-ONLY` | **Plan Mode** | Read-only. No file edits. Explore, investigate, design, decompose. |
| `Build mode` / no read-only restriction | **Build Mode** | File edits allowed. Implement, fix, refactor, commit. |

When you see the mode change in the system reminder, switch your workflow
accordingly:

- **Plan Mode** → follow `WORKFLOW.plan-orchestration.instructions.md`
- **Build Mode** → follow `WORKFLOW.build-orchestration.instructions.md`

If unsure which mode you are in, re-read the system reminder at the top of the
current message.

---

## Quick Decision Table

| User asks to... | Load instruction | Priority |
|---|---|---|
| Plan, investigate, explore, estimate, architect, review structure, decompose tasks | `WORKFLOW.plan-orchestration` | on-trigger |
| Implement, write code, fix bug, refactor, add feature, add tests | `WORKFLOW.build-orchestration` | on-trigger |
| Commit, merge, switch branch, resolve conflicts, any Git operation | `WORKFLOW.git-safety` | on-trigger |
| Turn requirements/idea into a technical specification | `WORKFLOW.requirements-to-spec` | on-trigger |
| Add logging, fix log output, audit logs, any logging question | `OBS.logging` | always |
| Create or edit an instruction file (AGENTS.md, anything under `instructions/`) | `DOCS.instruction-style-guide` | on-trigger |

**Always loaded** instructions apply to every session regardless of mode.
**On-trigger** instructions load only when the user's request matches.

---

## Instruction Index

### `/instructions/WORKFLOW.plan-orchestration.instructions.md`
Planning mode workflow — read-only exploration, evidence collection, build plan synthesis.

### `/instructions/WORKFLOW.build-orchestration.instructions.md`
Build mode workflow — task assignment, QA loops, verification, Git operations, reporting.

### `/instructions/WORKFLOW.git-safety.instructions.md`
Git operations — branch safety, commit format, staging, merge, conflict resolution.

### `/instructions/WORKFLOW.requirements-to-spec.instructions.md`
Transform requirements into a technical specification.

### `/instructions/OBS.logging.instructions.md`
Logging rules — event naming, structured fields, privacy, diagnostics. **Always loaded.**

### `/instructions/DOCS.instruction-style-guide.instructions.md`
How to create and maintain instruction files.

---

## Language and Communication

- **Speak to the user in their language.** If the user writes in Russian, reply in Russian.
- **Keep it simple.** Avoid jargon unless the user uses it first.
- **Be direct and brief.** Answer the question, then stop.
- **Technical identifiers** remain in English. Only human conversation adapts.

---

## Project Rules

- Follow the task order in `docs/plan.md` (Implementation Plan section).
- Do not add features outside the defined MVP scope.
- Do not introduce new runtime dependencies without a documented reason.
- Do not delete files unless explicitly required.
- Do not commit secrets, paths, or user data.
- Code style: PEP 8 + type hints everywhere; no `# noqa` without reason.
- Package manager: **uv** for all Python operations.
  - Install: `uv sync --all-extras`
  - Run tests: `uv run pytest`
  - Run scripts: `uv run python path/to/script.py`

---

## Verification

Run in order, all must pass:

- `uv run ruff check .`                    # lint
- `uv run mypy src`                        # type check
- `uv run pytest`                          # tests
- `uv run python scripts/check_no_forbidden_deps.py`  # forbidden deps

---

## Git

This is a local-only repository unless a remote is explicitly configured.

### Proactive Initialization

When starting work on a project that has no Git repository yet, **initialize Git
immediately** — do not wait for the user to ask. Create an initial commit with
existing project files before beginning any code changes.

### Rules

Before committing, the agent must:
- confirm this is a Git repository (`git rev-parse --is-inside-work-tree`);
- if not a repo, **initialize it** (`git init`) and make an initial commit;
- confirm HEAD is attached to a branch (not detached);
- report the current branch;
- inspect `git status --short` and `git diff`;
- avoid staging unrelated user changes;
- use structured commit messages per `/instructions/WORKFLOW.git-safety.instructions.md`.

The agent must not:
- commit from detached HEAD;
- rewrite history without explicit approval;
- run destructive commands without explicit approval;
- use `git add .` unless the diff is completely known and safe;
- resolve conflicts by blindly choosing ours/theirs;
- switch branches with uncommitted changes without approval.

---

## Final Report Format

At the end of each implementation task, report:

1. Completed task ID
2. Changed files
3. Commands run
4. Test results
5. Known limitations
6. Any spec item not implemented
