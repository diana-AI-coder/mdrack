CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    file_id UNINDEXED,
    section_id UNINDEXED,
    title,
    heading_path,
    content,
    tokenize = 'unicode61'
);
