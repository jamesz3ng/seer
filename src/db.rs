use anyhow::{Context, Result};
use bytemuck;
use rusqlite::{ffi::sqlite3_auto_extension, params, Connection};
use sqlite_vec::sqlite3_vec_init;
use std::cell::RefCell;

pub const EMBEDDING_DIM: usize = 384;

/// Result from a semantic search query
#[derive(Debug)]
pub struct SearchResult {
    pub id: i64,
    pub path: String,
    pub distance: f32,
}

pub struct Database {
    conn: RefCell<Connection>,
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

        Ok(Self {
            conn: RefCell::new(conn),
        })
    }

    pub fn batch_insert(&self, entries: &[(String, String, Vec<f32>)]) -> Result<usize> {
        if entries.is_empty() {
            return Ok(0);
        }

        let mut conn = self.conn.borrow_mut();
        let tx = conn.transaction()?;

        let indexed_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;

        let mut indexed = 0;

        {
            let mut meta_stmt = tx.prepare(
                "INSERT INTO file_metadata (path, content_hash, indexed_at) VALUES (?, ?, ?)",
            )?;
            let mut embed_stmt =
                tx.prepare("INSERT INTO embeddings (rowid, embedding) VALUES (?, ?)")?;
            let mut delete_stmt = tx.prepare("DELETE FROM file_metadata WHERE id = ?")?;

            for (path, hash, embedding) in entries {
                if meta_stmt.execute(params![path, hash, indexed_at]).is_err() {
                    continue;
                }

                let id = tx.last_insert_rowid();

                if embed_stmt
                    .execute(params![id, bytemuck::cast_slice::<f32, u8>(embedding)])
                    .is_err()
                {
                    let _ = delete_stmt.execute(params![id]);
                    continue;
                }

                indexed += 1;
            }
        }

        tx.commit()?;
        Ok(indexed)
    }

    pub fn insert(&self, path: &str, content_hash: &str, embedding: &[f32]) -> Result<i64> {
        let mut conn = self.conn.borrow_mut();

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
    pub fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchResult>> {
        let conn = self.conn.borrow();
        let mut stmt = conn.prepare(
            "SELECT e.rowid, e.distance, m.path
            FROM embeddings e
            JOIN file_metadata m ON e.rowid = m.id
            WHERE e.embedding MATCH ? AND k = ?
            ORDER BY e.distance",
        )?;

        let rows = stmt.query_map(
            params![bytemuck::cast_slice::<f32, u8>(query_embedding), limit],
            |row| {
                Ok(SearchResult {
                    id: row.get(0)?,
                    distance: row.get(1)?,
                    path: row.get(2)?,
                })
            },
        )?;

        let results: Vec<SearchResult> = rows.filter_map(|r| r.ok()).collect();
        Ok(results)
    }

    /// Get document ID by file path
    pub fn get_by_path(&self, path: &str) -> Result<Option<i64>> {
        let conn = self.conn.borrow();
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
        let mut conn = self.conn.borrow_mut();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM file_metadata WHERE id = ?", params![id])?;
        tx.execute("DELETE FROM embeddings WHERE rowid = ?", params![id])?;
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
        let conn = self.conn.borrow();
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
    pub fn update(&self, path: &str, content_hash: &str, embedding: &[f32]) -> Result<()> {
        let id = self
            .get_by_path(path)?
            .ok_or_else(|| anyhow::anyhow!("Document not found: {}", path))?;

        let mut conn = self.conn.borrow_mut();
        let tx = conn.transaction()?;

        let indexed_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;

        tx.execute(
            "UPDATE file_metadata SET content_hash = ?, indexed_at = ? WHERE id = ?",
            params![content_hash, indexed_at, id],
        )?;

        tx.execute("DELETE FROM embeddings WHERE rowid = ?", params![id])?;
        tx.execute(
            "INSERT INTO embeddings (rowid, embedding) VALUES (?, ?)",
            params![id, bytemuck::cast_slice::<f32, u8>(embedding)],
        )?;

        tx.commit()?;
        Ok(())
    }

    /// Get total count of indexed documents
    pub fn count(&self) -> Result<i64> {
        let conn = self.conn.borrow();
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM file_metadata", [], |row| row.get(0))?;
        Ok(count)
    }
}
