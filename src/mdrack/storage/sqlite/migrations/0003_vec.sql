-- sqlite-vec table will be created dynamically based on embedding dimensions
-- This migration creates a marker table to track vec setup
CREATE TABLE IF NOT EXISTS vec_config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR IGNORE INTO vec_config (key, value) VALUES ('dimensions', '1024');
