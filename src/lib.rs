use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use ignore::WalkBuilder;
use rayon::prelude::*;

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

/// Result of processing a single file in the parallel phase
enum FileOutcome {
    /// File was successfully processed and is ready for DB insertion
    Indexed {
        path: String,
        hash: String,
        chunks: Vec<(String, Vec<f32>)>,
        embed_time: Duration,
        parse_time: Duration,
        is_pdf: bool,
    },
    /// File was skipped (empty, unchanged, no valid chunks, etc.)
    Skipped,
    /// An error occurred while processing the file
    Error(String),
}

fn index(path: &str) {
    let start = Instant::now();

    // Ensure embedding model is downloaded before parallel processing
    println!("Initializing embedding model...");
    drop(embedder::Embedder::new().expect("Failed to initialise embedder"));

    let db = db::Database::open().expect("Failed to open database");

    // Phase 1: Collect all supported file paths
    let entries: Vec<_> = WalkBuilder::new(path)
        .build()
        .filter_map(|r| match r {
            Ok(e) => Some(e),
            Err(err) => {
                eprintln!("Error walking: {}", err);
                None
            }
        })
        .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()))
        .filter(|e| parser::is_supported(e.path()))
        .collect();

    println!(
        "Found {} supported files, processing in parallel...",
        entries.len()
    );

    // Phase 2: Process files in parallel (parse, hash, chunk, embed)
    // Each rayon thread gets its own Embedder instance via map_init (~20MB each).
    // Serialize creation to avoid ONNX runtime concurrent initialization crashes.
    let init_lock = std::sync::Mutex::new(());
    let results: Vec<FileOutcome> = entries
        .par_iter()
        .map_init(
            || {
                let _guard = init_lock.lock().unwrap();
                embedder::Embedder::new().expect("Failed to init embedder")
            },
            |embedder, entry| {
                let file_path = entry.path();
                let path_str = match file_path.to_str() {
                    Some(s) => s,
                    None => return FileOutcome::Skipped,
                };

                let is_pdf = file_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("pdf"))
                    .unwrap_or(false);

                // Hash raw file bytes first (fast) to skip unchanged files
                let file_hash = match hash_file_bytes(file_path) {
                    Ok(h) => h,
                    Err(err) => {
                        return FileOutcome::Error(format!("Error reading {}: {}", path_str, err));
                    }
                };

                match db.needs_reindex(path_str, &file_hash) {
                    Ok(false) => return FileOutcome::Skipped,
                    Ok(true) => {}
                    Err(err) => {
                        return FileOutcome::Error(format!(
                            "Error checking reindex for {}: {}",
                            path_str, err
                        ));
                    }
                }

                // Parse (expensive, only do if file changed)
                let parse_start = Instant::now();
                let content = match parser::parse_file(file_path) {
                    Ok(c) => c,
                    Err(err) => {
                        return FileOutcome::Error(format!("Error parsing {}: {}", path_str, err));
                    }
                };
                let parse_time = parse_start.elapsed();

                if content.is_empty() {
                    return FileOutcome::Skipped;
                }

                // Chunk
                let chunks: Vec<String> = chunker::chunk_text(&content)
                    .into_iter()
                    .filter(|c| c.len() >= 50)
                    .collect();

                if chunks.is_empty() {
                    return FileOutcome::Skipped;
                }

                // Embed in batches of 64
                const EMBED_BATCH_SIZE: usize = 64;
                let mut total_embed_time = Duration::ZERO;
                let mut all_embeddings: Vec<(String, Vec<f32>)> = Vec::with_capacity(chunks.len());

                for chunk_batch in chunks.chunks(EMBED_BATCH_SIZE) {
                    let texts: Vec<&str> = chunk_batch.iter().map(|s| s.as_str()).collect();
                    let embed_start = Instant::now();
                    match embedder.embed(texts) {
                        Ok(embeddings) => {
                            total_embed_time += embed_start.elapsed();
                            for (chunk, embedding) in chunk_batch.iter().zip(embeddings) {
                                all_embeddings.push((chunk.clone(), embedding));
                            }
                        }
                        Err(err) => {
                            return FileOutcome::Error(format!(
                                "Error embedding {}: {}",
                                path_str, err
                            ));
                        }
                    }
                }

                FileOutcome::Indexed {
                    path: path_str.to_string(),
                    hash: file_hash,
                    chunks: all_embeddings,
                    embed_time: total_embed_time,
                    parse_time,
                    is_pdf,
                }
            },
        )
        .collect();

    // Phase 3: Aggregate stats and write results to DB sequentially
    let mut stats = IndexStats::default();
    let db_start = Instant::now();

    for result in results {
        match result {
            FileOutcome::Skipped => {
                stats.files_skipped += 1;
            }
            FileOutcome::Error(msg) => {
                eprintln!("{}", msg);
                stats.files_errored += 1;
            }
            FileOutcome::Indexed {
                path,
                hash,
                chunks,
                embed_time,
                parse_time,
                is_pdf,
            } => {
                let chunk_count = chunks.len();
                stats.embedding_time += embed_time;
                stats.parsing_time += parse_time;
                if is_pdf {
                    stats.pdf_parsing_time += parse_time;
                    stats.pdf_count += 1;
                } else {
                    stats.other_file_count += 1;
                }

                match db.replace_file(&path, &hash, &chunks) {
                    Ok(()) => {
                        stats.files_indexed += 1;
                        println!("Indexed {} ({} chunks)", path, chunk_count);
                    }
                    Err(err) => {
                        eprintln!("Error writing {} to DB: {}", path, err);
                        stats.files_errored += 1;
                    }
                }
            }
        }
    }
    stats.db_time = db_start.elapsed();

    let elapsed = start.elapsed();
    stats.print_summary(elapsed);
}

fn hash_file_bytes(path: &std::path::Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hex::encode(hasher.finalize()))
}

fn search(query: &str) {
    let mut embedder = embedder::Embedder::new().expect("Failed to initialise embedder");
    let db = db::Database::open().expect("Failed to open database");

    let embeddings = embedder.embed(vec![query]).expect("Failed to embed query");

    let results = db
        .search(&embeddings[0])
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
