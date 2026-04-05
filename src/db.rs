use anyhow::{Context, Result};
use bytemuck;
use rusqlite::{ffi::sqlite3_auto_extension, params, Connection};
use sqlite_vec::sqlite3_vec_init;
use std::sync::Mutex;

pub const EMBEDDING_DIM: usize = 384;

/// Result from a semantic search query
#[derive(Debug)]
pub struct SearchResult {
    pub file_id: i64,
    pub path: String,
    pub snippet: String,
    pub distance: f32,
}

pub struct Database {
    conn: Mutex<Connection>,
}

impl Database {
    /// Open the database at the default location
    /// - macOS: ~/Library/Application Support/seer/index.db
    /// - Linux: ~/.local/share/seer/index.db
    /// - Windows: C:\Users\<User>\AppData\Roaming\seer\index.db
    pub fn open() -> Result<Self> {
        let data_dir =
            dirs::data_dir().context("Could not determine data directory for your platform")?;
        let path = data_dir.join("seer").join("index.db");

        // SAFETY: sqlite3_vec_init is a valid SQLite extension entry point.
        // We transmute it to match the function pointer type expected by sqlite3_auto_extension.
        unsafe {
            sqlite3_auto_extension(Some(std::mem::transmute(sqlite3_vec_init as *const ())));
        }

        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create database directory: {:?}", parent))?;
        }

        let conn = Connection::open(path)?;

        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA cache_size = -64000;
             PRAGMA temp_store = MEMORY;",
        )?;

        // Create metadata table for file information
        conn.execute(
            "CREATE TABLE IF NOT EXISTS file_metadata (
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL UNIQUE,
                content_hash TEXT NOT NULL,
                indexed_at INTEGER NOT NULL
            )",
            [],
        )?;

        // Create vector table for embeddings
        conn.execute(
            &format!(
                "CREATE VIRTUAL TABLE IF NOT EXISTS embeddings USING vec0(
                    embedding float[{EMBEDDING_DIM}]
                )"
            ),
            [],
        )?;

        // Create chunks table for storing chunk text
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                file_id INTEGER NOT NULL REFERENCES file_metadata(id),
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                UNIQUE(file_id, chunk_index)
            )",
            [],
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn batch_insert(
        &self,
        entries: &[(String, String, Vec<(String, Vec<f32>)>)],
    ) -> Result<usize> {
        if entries.is_empty() {
            return Ok(0);
        }

        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;

        let indexed_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;

        let mut indexed = 0;

        {
            let mut meta_stmt = tx.prepare(
                "INSERT INTO file_metadata (path, content_hash, indexed_at) VALUES (?, ?, ?)",
            )?;
            let mut chunk_stmt =
                tx.prepare("INSERT INTO chunks (file_id, chunk_index, text) VALUES (?, ?, ?)")?;
            let mut embed_stmt =
                tx.prepare("INSERT INTO embeddings (rowid, embedding) VALUES (?, ?)")?;
            let mut delete_meta_stmt = tx.prepare("DELETE FROM file_metadata WHERE id = ?")?;

            for (path, hash, chunks) in entries {
                if meta_stmt.execute(params![path, hash, indexed_at]).is_err() {
                    continue;
                }

                let file_id = tx.last_insert_rowid();

                let mut all_chunks_ok = true;
                for (i, (text, embedding)) in chunks.iter().enumerate() {
                    if chunk_stmt
                        .execute(params![file_id, i as i64, text])
                        .is_err()
                    {
                        all_chunks_ok = false;
                        break;
                    }

                    let chunk_id = tx.last_insert_rowid();

                    if embed_stmt
                        .execute(params![
                            chunk_id,
                            bytemuck::cast_slice::<f32, u8>(embedding)
                        ])
                        .is_err()
                    {
                        all_chunks_ok = false;
                        break;
                    }
                }

                if all_chunks_ok {
                    indexed += 1;
                } else {
                    let _ = delete_meta_stmt.execute(params![file_id]);
                }
            }
        }

        tx.commit()?;
        Ok(indexed)
    }

    pub fn insert(&self, path: &str, content_hash: &str, embedding: &[f32]) -> Result<i64> {
        let mut conn = self.conn.lock().unwrap();

        let indexed_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;

        let tx = conn.transaction()?;

        tx.execute(
            "INSERT INTO file_metadata (path, content_hash, indexed_at) VALUES (?, ?, ?)",
            params![path, content_hash, indexed_at],
        )?;

        let id = tx.last_insert_rowid();

        tx.execute(
            "INSERT INTO embeddings (rowid, embedding) VALUES (?, ?)",
            params![id, bytemuck::cast_slice::<f32, u8>(embedding)],
        )?;

        tx.commit()?;
        Ok(id)
    }

    /// Search for similar documents by embedding vector
    /// Returns results grouped by file, ranked by best-matching chunk distance
    pub fn search(&self, query_embedding: &[f32]) -> Result<Vec<SearchResult>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "WITH candidates AS (
                SELECT e.rowid as chunk_id, e.distance, m.id as file_id, m.path, c.text
                FROM embeddings e
                JOIN chunks c ON e.rowid = c.id
                JOIN file_metadata m ON c.file_id = m.id
                WHERE e.embedding MATCH ? AND k = 50
            ),
            ranked AS (
                SELECT file_id, distance, path, text,
                       ROW_NUMBER() OVER (PARTITION BY path ORDER BY distance) as rn
                FROM candidates
            )
            SELECT file_id, distance, path, text
            FROM ranked
            WHERE rn = 1
            ORDER BY distance
            LIMIT 5",
        )?;

        let rows = stmt.query_map(
            params![bytemuck::cast_slice::<f32, u8>(query_embedding)],
            |row| {
                Ok(SearchResult {
                    file_id: row.get(0)?,
                    distance: row.get(1)?,
                    path: row.get(2)?,
                    snippet: row.get(3)?,
                })
            },
        )?;

        let results: Vec<SearchResult> = rows.filter_map(|r| r.ok()).collect();
        Ok(results)
    }

    /// Get document ID by file path
    pub fn get_by_path(&self, path: &str) -> Result<Option<i64>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT id FROM file_metadata WHERE path = ?")?;

        let result = stmt.query_row(params![path], |row| row.get(0));

        match result {
            Ok(id) => Ok(Some(id)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Delete a document by ID
    pub fn delete(&self, id: i64) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM chunks WHERE file_id = ?", params![id])?;
        tx.execute("DELETE FROM file_metadata WHERE id = ?", params![id])?;
        tx.execute(
            "DELETE FROM embeddings WHERE rowid IN (SELECT id FROM chunks WHERE file_id = ?)",
            params![id],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Delete a document by path
    pub fn delete_by_path(&self, path: &str) -> Result<bool> {
        if let Some(id) = self.get_by_path(path)? {
            self.delete(id)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Check if a file needs re-indexing based on content hash
    pub fn needs_reindex(&self, path: &str, content_hash: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT content_hash FROM file_metadata WHERE path = ?")?;

        let result: std::result::Result<String, _> =
            stmt.query_row(params![path], |row| row.get(0));

        match result {
            Ok(existing_hash) => Ok(existing_hash != content_hash),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(true),
            Err(e) => Err(e.into()),
        }
    }

    /// Update an existing document's embedding and hash
    pub fn update(
        &self,
        path: &str,
        content_hash: &str,
        chunks: &[(String, Vec<f32>)],
    ) -> Result<()> {
        let id = self
            .get_by_path(path)?
            .ok_or_else(|| anyhow::anyhow!("Document not found: {}", path))?;

        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;

        let indexed_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;

        tx.execute(
            "UPDATE file_metadata SET content_hash = ?, indexed_at = ? WHERE id = ?",
            params![content_hash, indexed_at, id],
        )?;

        tx.execute("DELETE FROM chunks WHERE file_id = ?", params![id])?;
        tx.execute(
            "DELETE FROM embeddings WHERE rowid IN (SELECT id FROM chunks WHERE file_id = ?)",
            params![id],
        )?;

        {
            let mut chunk_stmt =
                tx.prepare("INSERT INTO chunks (file_id, chunk_index, text) VALUES (?, ?, ?)")?;
            let mut embed_stmt =
                tx.prepare("INSERT INTO embeddings (rowid, embedding) VALUES (?, ?)")?;

            for (i, (text, embedding)) in chunks.iter().enumerate() {
                chunk_stmt.execute(params![id, i as i64, text])?;
                let chunk_id = tx.last_insert_rowid();
                embed_stmt.execute(params![
                    chunk_id,
                    bytemuck::cast_slice::<f32, u8>(embedding)
                ])?;
            }
        }

        tx.commit()?;
        Ok(())
    }

    /// Get total count of indexed documents
    pub fn count(&self) -> Result<i64> {
        let conn = self.conn.lock().unwrap();
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM file_metadata", [], |row| row.get(0))?;
        Ok(count)
    }

    /// Replace a file's embeddings atomically (delete old data if exists, then insert new)
    /// This ensures data integrity: either the file is fully indexed or not at all.
    pub fn replace_file(
        &self,
        path: &str,
        content_hash: &str,
        chunks: &[(String, Vec<f32>)],
    ) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;

        let indexed_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;

        // Check if file already exists and delete old data if so
        let existing_id: Option<i64> = tx
            .query_row(
                "SELECT id FROM file_metadata WHERE path = ?",
                params![path],
                |row| row.get(0),
            )
            .ok();

        if let Some(file_id) = existing_id {
            // Get all chunk IDs for this file to delete their embeddings
            let chunk_ids: Vec<i64> = {
                let mut stmt = tx.prepare("SELECT id FROM chunks WHERE file_id = ?")?;
                let rows = stmt.query_map(params![file_id], |row| row.get(0))?;
                rows.filter_map(|r| r.ok()).collect()
            };

            // Delete embeddings for all chunks
            for chunk_id in chunk_ids {
                tx.execute("DELETE FROM embeddings WHERE rowid = ?", params![chunk_id])?;
            }

            // Delete chunks and metadata
            tx.execute("DELETE FROM chunks WHERE file_id = ?", params![file_id])?;
            tx.execute("DELETE FROM file_metadata WHERE id = ?", params![file_id])?;
        }

        // Insert new file metadata
        tx.execute(
            "INSERT INTO file_metadata (path, content_hash, indexed_at) VALUES (?, ?, ?)",
            params![path, content_hash, indexed_at],
        )?;
        let file_id = tx.last_insert_rowid();

        // Insert all chunks and embeddings
        {
            let mut chunk_stmt =
                tx.prepare("INSERT INTO chunks (file_id, chunk_index, text) VALUES (?, ?, ?)")?;
            let mut embed_stmt =
                tx.prepare("INSERT INTO embeddings (rowid, embedding) VALUES (?, ?)")?;

            for (i, (text, embedding)) in chunks.iter().enumerate() {
                chunk_stmt.execute(params![file_id, i as i64, text])?;
                let chunk_id = tx.last_insert_rowid();
                embed_stmt.execute(params![
                    chunk_id,
                    bytemuck::cast_slice::<f32, u8>(embedding)
                ])?;
            }
        }

        tx.commit()?;
        Ok(())
    }
}
