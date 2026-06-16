"""Markdown parser that converts raw Markdown into Document IR blocks."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

from mdrack.markdown.ir import MarkdownBlock, ParsedDocument

_FENCE_RE = re.compile(r"^(`{3,}|~{3,})(\w*)\s*$")
_TABLE_RE = re.compile(r"^\|.+\|$")
_TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)")
_BLOCKQUOTE_RE = re.compile(r"^>\s?")
_FRONTMATTER_DELIM = "---"


def _parse_frontmatter(lines: list[str]) -> tuple[dict[str, Any], int]:
    """Parse YAML-like frontmatter delimited by ---.

    Returns (frontmatter_dict, end_line_index).
    end_line_index is the index of the line *after* the closing ---.
    If no valid frontmatter, returns ({}, 0).
    """
    if not lines or lines[0].strip() != _FRONTMATTER_DELIM:
        return {}, 0

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == _FRONTMATTER_DELIM:
            end_idx = i
            break
    if end_idx == -1:
        return {}, 0

    fm: dict[str, Any] = {}
    current_key: str | None = None
    current_value_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_key, current_value_lines
        if current_key is not None:
            raw = "\n".join(current_value_lines).strip()
            fm[current_key] = _coerce_yaml_value(raw)
            current_key = None
            current_value_lines = []

    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- ") and current_key is not None:
            current_value_lines.append(stripped)
            continue
        match = re.match(r"^(\w[\w\s]*):\s*(.*)", stripped)
        if match:
            _flush()
            key = match.group(1).strip()
            val = match.group(2).strip()
            current_key = key
            current_value_lines = [val] if val else []
        else:
            current_value_lines.append(stripped)
    _flush()
    return fm, end_idx + 1


def _coerce_yaml_value(raw: str) -> Any:
    """Best-effort coercion of a simple YAML scalar."""
    if not raw:
        return ""
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        items = [_coerce_yaml_value(item.strip()) for item in inner.split(",")]
        return items
    if raw.lower() in ("true", "yes"):
        return True
    if raw.lower() in ("false", "no"):
        return False
    if raw.lower() == "null":
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if (raw.startswith('"') and raw.endswith('"')) or (
        raw.startswith("'") and raw.endswith("'")
    ):
        return raw[1:-1]
    return raw


def _detect_heading(line: str) -> tuple[int, str] | None:
    """Return (level, text) if line is a heading, else None."""
    m = _HEADING_RE.match(line)
    if m:
        return len(m.group(1)), m.group(2).strip()
    return None


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return bool(_TABLE_RE.match(stripped) or _TABLE_SEP_RE.match(stripped))


def _is_blockquote(line: str) -> bool:
    return bool(_BLOCKQUOTE_RE.match(line.strip()))


def _is_list_line(line: str) -> bool:
    stripped = line.lstrip()
    return bool(re.match(r"[-*+]\s", stripped) or re.match(r"\d+\.\s", stripped))


def _is_blank(line: str) -> bool:
    return line.strip() == ""


def parse_markdown(path: str, raw: str) -> ParsedDocument:
    """Parse raw Markdown into a ParsedDocument with ordered blocks."""
    content_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    lines = raw.split("\n")
    line_count = len(lines)

    frontmatter, fm_end = _parse_frontmatter(lines)

    # Determine title from H1 or filename stem
    title = Path(path).stem
    for line in lines[fm_end:]:
        h = _detect_heading(line)
        if h is not None and h[0] == 1:
            title = h[1]
            break

    blocks: list[MarkdownBlock] = []
    block_counter = 0
    i = fm_end

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip blank lines
        if _is_blank(line):
            i += 1
            continue

        # Fenced code / mermaid
        fence_match = _FENCE_RE.match(stripped)
        if fence_match:
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            lang = fence_match.group(2).strip().lower()
            start_line = i + 1  # 1-indexed
            content_lines = [line]
            i += 1
            while i < len(lines):
                cur = lines[i]
                content_lines.append(cur)
                cur_stripped = cur.strip()
                if (
                    cur_stripped.startswith(fence_char * fence_len)
                    and len(cur_stripped.replace(fence_char, "").strip()) == 0
                    and len(cur_stripped) >= fence_len
                ):
                    end_line = i + 1
                    i += 1
                    break
                i += 1
            else:
                # Unterminated fence — treat rest as code
                end_line = line_count

            block_counter += 1
            kind: Literal["mermaid", "code"] = "mermaid" if lang == "mermaid" else "code"
            blocks.append(
                MarkdownBlock(
                    block_id=f"blk_{block_counter:03d}",
                    kind=kind,
                    text="\n".join(content_lines),
                    start_line=start_line,
                    end_line=end_line,
                    code_language=lang or None,
                )
            )
            continue

        # Heading
        heading = _detect_heading(line)
        if heading is not None:
            level, text = heading
            block_counter += 1
            blocks.append(
                MarkdownBlock(
                    block_id=f"blk_{block_counter:03d}",
                    kind="heading",
                    text=stripped,
                    start_line=i + 1,
                    end_line=i + 1,
                    heading_level=level,
                )
            )
            i += 1
            continue

        # Blockquote
        if _is_blockquote(line):
            start_line = i + 1
            quote_lines = [line]
            i += 1
            while i < len(lines) and _is_blockquote(lines[i]):
                quote_lines.append(lines[i])
                i += 1
            block_counter += 1
            blocks.append(
                MarkdownBlock(
                    block_id=f"blk_{block_counter:03d}",
                    kind="quote",
                    text="\n".join(quote_lines),
                    start_line=start_line,
                    end_line=i,
                )
            )
            continue

        # Table
        if _is_table_line(line):
            start_line = i + 1
            table_lines = [line]
            i += 1
            while i < len(lines) and _is_table_line(lines[i]):
                table_lines.append(lines[i])
                i += 1
            block_counter += 1
            blocks.append(
                MarkdownBlock(
                    block_id=f"blk_{block_counter:03d}",
                    kind="table",
                    text="\n".join(table_lines),
                    start_line=start_line,
                    end_line=i,
                )
            )
            continue

        # List
        if _is_list_line(line):
            start_line = i + 1
            list_lines = [line]
            i += 1
            while i < len(lines):
                cur = lines[i]
                if _is_blank(cur):
                    # Allow one blank line inside list; stop if blank+non-list
                    peek = i + 1
                    if peek < len(lines) and _is_list_line(lines[peek]):
                        list_lines.append(cur)
                        i += 1
                        continue
                    break
                if _is_list_line(cur) or cur.startswith("  ") or cur.startswith("\t"):
                    list_lines.append(cur)
                    i += 1
                else:
                    break
            block_counter += 1
            blocks.append(
                MarkdownBlock(
                    block_id=f"blk_{block_counter:03d}",
                    kind="list",
                    text="\n".join(list_lines),
                    start_line=start_line,
                    end_line=i,
                )
            )
            continue

        # Paragraph (default) — accumulate contiguous non-blank lines
        start_line = i + 1
        para_lines = [line]
        i += 1
        while i < len(lines):
            cur = lines[i]
            if _is_blank(cur):
                break
            # Stop if next line starts a new block type
            if (
                _FENCE_RE.match(cur.strip())
                or _detect_heading(cur)
                or _is_blockquote(cur)
                or _is_table_line(cur)
                or _is_list_line(cur)
            ):
                break
            para_lines.append(cur)
            i += 1
        block_counter += 1
        blocks.append(
            MarkdownBlock(
                block_id=f"blk_{block_counter:03d}",
                kind="paragraph",
                text="\n".join(para_lines),
                start_line=start_line,
                end_line=i,
            )
        )

    return ParsedDocument(
        path=path,
        title=title,
        raw_markdown=raw,
        frontmatter=frontmatter,
        blocks=blocks,
        line_count=line_count,
        content_hash=content_hash,
    )
