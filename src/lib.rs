use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use ignore::WalkBuilder;

mod chunker;
mod db;
pub mod embedder;
mod parser;

#[derive(Debug, Parser)]
#[command(name = "seer")]
#[command(about = "A CLI tool", long_about = None)]
pub struct Config {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    Index {
        path: String,
    },

    Search {
        query: String,
    },

    /// Delete the database file
    DeleteDb {
        #[arg(long)]
        confirm: bool,
    },
}

/// Tracks timing and counts during indexing for performance analysis
#[derive(Debug, Default)]
struct IndexStats {
    files_indexed: usize,
    files_skipped: usize,
    files_errored: usize,
    // Parsing timing
    parsing_time: Duration,
    pdf_parsing_time: Duration,
    pdf_count: usize,
    other_file_count: usize,
    // Embedding timing
    embedding_time: Duration,
    // Database timing
    db_time: Duration,
}

impl IndexStats {
    fn print_summary(&self, total_elapsed: Duration) {
        println!("\nIndexed in {:.2}s", total_elapsed.as_secs_f64());
        println!("  Indexed/updated: {}", self.files_indexed);
        println!("  Skipped (unchanged): {}", self.files_skipped);
        println!("  Errored: {}", self.files_errored);

        let total_secs = total_elapsed.as_secs_f64();
        if total_secs > 0.0 {
            println!("\nTiming breakdown:");

            // Parsing breakdown
            let parsing_secs = self.parsing_time.as_secs_f64();
            let parsing_pct = (parsing_secs / total_secs) * 100.0;
            println!(
                "  Parsing files:    {:>7.2}s ({:>5.1}%)",
                parsing_secs, parsing_pct
            );

            if self.pdf_count > 0 {
                let pdf_secs = self.pdf_parsing_time.as_secs_f64();
                let avg_pdf = pdf_secs / self.pdf_count as f64;
                println!(
                    "    - PDF files:    {:>7.2}s ({} files, avg {:.2}s/file)",
                    pdf_secs, self.pdf_count, avg_pdf
                );
            }

            if self.other_file_count > 0 {
                let other_secs = (self.parsing_time - self.pdf_parsing_time).as_secs_f64();
                println!(
                    "    - Other files:  {:>7.2}s ({} files)",
                    other_secs, self.other_file_count
                );
            }

            // Embedding breakdown
            let embed_secs = self.embedding_time.as_secs_f64();
            let embed_pct = (embed_secs / total_secs) * 100.0;
            println!(
                "  Embedding:        {:>7.2}s ({:>5.1}%)",
                embed_secs, embed_pct
            );

            // Database breakdown
            let db_secs = self.db_time.as_secs_f64();
            let db_pct = (db_secs / total_secs) * 100.0;
            println!("  Database:         {:>7.2}s ({:>5.1}%)", db_secs, db_pct);

            // Other (walking, hashing, etc.)
            let accounted = parsing_secs + embed_secs + db_secs;
            let other_secs = total_secs - accounted;
            if other_secs > 0.1 {
                let other_pct = (other_secs / total_secs) * 100.0;
                println!(
                    "  Other (walk/hash):{:>7.2}s ({:>5.1}%)",
                    other_secs, other_pct
                );
            }
        }
    }
}

pub fn run(config: Config) {
    match config.command {
        Commands::Index { path } => index(&path),
        Commands::Search { query } => search(&query),
        Commands::DeleteDb { confirm } => delete_db(confirm),
    }
}

fn index(path: &str) {
    let start = Instant::now();

    let mut embedder = embedder::Embedder::new().expect("Failed to initialise embedder");
    let db = db::Database::open().expect("Failed to open database");

    const MAX_CHUNKS_PER_BATCH: usize = 64;
    let mut batch: Vec<(String, String, Vec<String>)> = Vec::with_capacity(MAX_CHUNKS_PER_BATCH);
    let mut total_chunks = 0;
    let mut stats = IndexStats::default();

    let walker = WalkBuilder::new(path).build();
    for result in walker {
        println!("current at {:?}", result);

        let entry = match result {
            Ok(e) => e,
            Err(err) => {
                eprintln!("Error walking: {}", err);
                continue;
            }
        };

        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }

        let file_path = entry.path();
        if !parser::is_supported(file_path) {
            continue;
        }

        // Get file extension for timing categorization
        let extension = file_path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("")
            .to_lowercase();

        // Time the parsing operation
        let parse_start = Instant::now();
        let content = match parser::parse_file(file_path) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("Error parsing {}: {}", file_path.display(), err);
                stats.files_errored += 1;
                continue;
            }
        };
        let parse_elapsed = parse_start.elapsed();

        // Skip empty content (e.g., non-UTF8 files, empty files)
        if content.is_empty() {
            stats.files_skipped += 1;
            continue;
        }

        // Accumulate parsing time by file type
        stats.parsing_time += parse_elapsed;
        if extension == "pdf" {
            stats.pdf_parsing_time += parse_elapsed;
            stats.pdf_count += 1;
        } else {
            stats.other_file_count += 1;
        }

        let content_hash = hash_content(&content);
        let chunks: Vec<String> = chunker::chunk_text(&content)
            .into_iter()
            .filter(|c| c.len() >= 50)
            .collect();

        if chunks.is_empty() {
            stats.files_skipped += 1;
            continue;
        }

        let path_str = file_path.to_str().unwrap_or("");

        match db.needs_reindex(path_str, &content_hash) {
            Ok(false) => {
                stats.files_skipped += 1;
                continue;
            }
            Ok(true) => {}
            Err(err) => {
                eprintln!("Error checking reindex for {}: {}", path_str, err);
                stats.files_errored += 1;
                continue;
            }
        }

        total_chunks += chunks.len();
        batch.push((path_str.to_string(), content_hash, chunks));

        if total_chunks >= MAX_CHUNKS_PER_BATCH {
            match flush_batch(&mut embedder, &db, &mut batch) {
                Ok((count, embed_time, db_time)) => {
                    stats.files_indexed += count;
                    stats.embedding_time += embed_time;
                    stats.db_time += db_time;
                }
                Err(err) => eprintln!("Error flushing batch: {}", err),
            }
            total_chunks = 0;
        }
    }

    if !batch.is_empty() {
        match flush_batch(&mut embedder, &db, &mut batch) {
            Ok((count, embed_time, db_time)) => {
                stats.files_indexed += count;
                stats.embedding_time += embed_time;
                stats.db_time += db_time;
            }
            Err(err) => eprintln!("Error flushing batch: {}", err),
        }
    }

    let elapsed = start.elapsed();
    stats.print_summary(elapsed);
}

/// Flushes a batch of files by embedding them and inserting into the database.
/// Returns (count, embedding_time, db_time) for performance tracking.
fn flush_batch(
    embedder: &mut embedder::Embedder,
    db: &db::Database,
    batch: &mut Vec<(String, String, Vec<String>)>,
) -> anyhow::Result<(usize, Duration, Duration)> {
    // Flatten all chunks across files into a single list for embedding
    let all_texts: Vec<&str> = batch
        .iter()
        .flat_map(|(_, _, chunks)| chunks.iter().map(|t| t.as_str()))
        .collect();

    // Time the embedding operation
    let embed_start = Instant::now();
    let embeddings = embedder.embed(all_texts)?;
    let embed_time = embed_start.elapsed();

    // Map embeddings back to their chunks
    let mut embed_idx = 0;
    let entries: Vec<(String, String, Vec<(String, Vec<f32>)>)> = batch
        .drain(..)
        .map(|(path, hash, chunks)| {
            let chunk_count = chunks.len();
            let chunks_with_embeddings: Vec<(String, Vec<f32>)> = chunks
                .into_iter()
                .map(|text| {
                    let embedding = embeddings[embed_idx].clone();
                    embed_idx += 1;
                    (text, embedding)
                })
                .collect();
            assert_eq!(chunk_count, chunks_with_embeddings.len());
            (path, hash, chunks_with_embeddings)
        })
        .collect();

    // Time the database operation
    let db_start = Instant::now();
    let count = db.batch_insert(&entries)?;
    let db_time = db_start.elapsed();

    println!("Flushed {} files", count);
    Ok((count, embed_time, db_time))
}

fn hash_content(content: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

fn search(query: &str) {
    let mut embedder = embedder::Embedder::new().expect("Failed to initialise embedder");
    let db = db::Database::open().expect("Failed to open database");

    let embeddings = embedder.embed(vec![query]).expect("Failed to embed query");

    let results = db
        .search(&embeddings[0], 5)
        .expect("Failed to search database");

    if results.is_empty() {
        println!("No results found for: {}", query);
        return;
    }

    for (i, result) in results.iter().enumerate() {
        println!(
            "{}. {} (distance: {:.4})",
            i + 1,
            result.path,
            result.distance
        );
        println!("   {}", truncate_snippet(&result.snippet));
    }
}

fn truncate_snippet(text: &str) -> String {
    let max_len = 120;
    if text.len() <= max_len {
        text.trim().to_string()
    } else {
        format!("{}...", &text[..max_len].trim())
    }
}

fn delete_db(confirm: bool) {
    if !confirm {
        eprintln!("Use --confirm to delete the database");
        return;
    }

    let data_dir = dirs::data_dir().expect("Could not determine data directory");
    let db_path = data_dir.join("seer").join("index.db");

    println!("Database path: {}", db_path.display());

    if db_path.exists() {
        std::fs::remove_file(&db_path).expect("Failed to delete database file");
        println!("Database deleted");
    } else {
        println!("No database found");
    }
}
