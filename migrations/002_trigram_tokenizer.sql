-- 002: switch chunks_fts tokenizer from unicode61 to trigram
-- Reason: unicode61 cannot segment CJK; concatenated strings like "文字化け修正"
-- are unsearchable. trigram enables substring match via 3-char sliding window.
-- chunks_fts is contentless (content='') so we drop and rebuild from chunks.

DROP TABLE IF EXISTS chunks_fts;

CREATE VIRTUAL TABLE chunks_fts USING fts5(
  path,
  heading,
  heading_path,
  text,
  content='',
  tokenize='trigram'
);

INSERT INTO chunks_fts (rowid, path, heading, heading_path, text)
SELECT chunks.id, files.path, chunks.heading, chunks.heading_path, chunks.text
FROM chunks
JOIN files ON files.id = chunks.file_id;
