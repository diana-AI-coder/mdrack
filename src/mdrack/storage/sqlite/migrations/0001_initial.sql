CREATE TABLE IF NOT EXISTS files (
    file_id TEXT PRIMARY KEY,
    root_path TEXT NOT NULL,
    relative_path TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    title TEXT,
    content_hash TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    mtime_ns INTEGER NOT NULL DEFAULT 0,
    char_count INTEGER NOT NULL DEFAULT 0,
    token_estimate INTEGER,
    raw_markdown TEXT NOT NULL,
    frontmatter_json TEXT,
    status TEXT NOT NULL DEFAULT 'indexed',
    indexed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sections (
    section_id TEXT PRIMARY KEY,
    file_id TEXT NOT NULL REFERENCES files(file_id),
    parent_section_id TEXT REFERENCES sections(section_id),
    heading_level INTEGER NOT NULL DEFAULT 1,
    heading TEXT NOT NULL,
    heading_path_json TEXT NOT NULL DEFAULT '[]',
    start_line INTEGER NOT NULL DEFAULT 1,
    end_line INTEGER NOT NULL DEFAULT 1,
    char_count INTEGER NOT NULL DEFAULT 0,
    token_estimate INTEGER,
    section_index INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    file_id TEXT NOT NULL REFERENCES files(file_id),
    section_id TEXT REFERENCES sections(section_id),
    chunk_index INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    embedding_text TEXT NOT NULL,
    heading_path_json TEXT NOT NULL DEFAULT '[]',
    content_type TEXT NOT NULL DEFAULT 'text',
    code_language TEXT,
    start_line INTEGER NOT NULL DEFAULT 1,
    end_line INTEGER NOT NULL DEFAULT 1,
    char_count INTEGER NOT NULL DEFAULT 0,
    token_estimate INTEGER,
    content_hash TEXT NOT NULL,
    embedding_text_hash TEXT NOT NULL,
    previous_chunk_id TEXT REFERENCES chunks(chunk_id),
    next_chunk_id TEXT REFERENCES chunks(chunk_id),
    block_ranges_json TEXT
);

CREATE TABLE IF NOT EXISTS embedding_profiles (
    profile_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL DEFAULT 'lmstudio',
    base_url TEXT NOT NULL DEFAULT 'http://localhost:1234/v1',
    model_name TEXT NOT NULL,
    dimensions INTEGER NOT NULL DEFAULT 1024,
    document_instruction TEXT,
    query_instruction TEXT,
    embedding_text_version TEXT NOT NULL DEFAULT 'v1',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
    profile_id TEXT NOT NULL REFERENCES embedding_profiles(profile_id),
    vector_rowid TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding_text_hash TEXT NOT NULL,
    embedded_at TEXT NOT NULL DEFAULT (datetime('now')),
    status TEXT NOT NULL DEFAULT 'ready',
    PRIMARY KEY (chunk_id, profile_id)
);

CREATE TABLE IF NOT EXISTS index_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    files_seen INTEGER NOT NULL DEFAULT 0,
    files_changed INTEGER NOT NULL DEFAULT 0,
    chunks_created INTEGER NOT NULL DEFAULT 0,
    chunks_deleted INTEGER NOT NULL DEFAULT 0,
    embeddings_created INTEGER NOT NULL DEFAULT 0,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS diagnostics (
    diagnostic_id TEXT PRIMARY KEY,
    file_id TEXT REFERENCES files(file_id),
    chunk_id TEXT REFERENCES chunks(chunk_id),
    severity TEXT NOT NULL DEFAULT 'info',
    code TEXT NOT NULL,
    message TEXT NOT NULL,
    line INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
