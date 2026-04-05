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

struct ParsedFile {
    path: String,
    hash: String,
    is_pdf: bool,
    chunks: Vec<String>,
    parse_time: Duration,
}

#[derive(Debug, Default)]
struct IndexStats {
    files_indexed: usize,
    files_skipped: usize,
    files_errored: usize,
    parsing_time: Duration,
    pdf_parsing_time: Duration,
    pdf_count: usize,
    other_file_count: usize,
    embedding_time: Duration,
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

            let embed_secs = self.embedding_time.as_secs_f64();
            let embed_pct = (embed_secs / total_secs) * 100.0;
            println!(
                "  Embedding:        {:>7.2}s ({:>5.1}%)",
                embed_secs, embed_pct
            );

            let db_secs = self.db_time.as_secs_f64();
            let db_pct = (db_secs / total_secs) * 100.0;
            println!("  Database:         {:>7.2}s ({:>5.1}%)", db_secs, db_pct);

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

    let db = db::Database::open().expect("Failed to open database");

    // Phase 1: Parallel Parse and Chunk (Rayon handles I/O concurrency)
    println!("Phase 1: Walking directory and collecting files...");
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
        "Found {} supported files, parsing in parallel...",
        entries.len()
    );

    let parse_results: Vec<ParsedFile> = entries
        .par_iter()
        .filter_map(|entry| {
            let file_path = entry.path();
            let path_str = file_path.to_str()?;

            let is_pdf = file_path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("pdf"))
                .unwrap_or(false);

            // Hash file content
            let file_hash = match hash_file_bytes(file_path) {
                Ok(h) => h,
                Err(err) => {
                    eprintln!("Error reading {}: {}", path_str, err);
                    return None;
                }
            };

            // Check if file needs reindexing (DB is thread-safe with Mutex)
            match db.needs_reindex(path_str, &file_hash) {
                Ok(false) => return None, // Skip unchanged files
                Ok(true) => {}
                Err(err) => {
                    eprintln!("Error checking reindex for {}: {}", path_str, err);
                    return None;
                }
            }

            // Parse file content
            let parse_start = Instant::now();
            let content = match parser::parse_file(file_path) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("Error parsing {}: {}", path_str, err);
                    return None;
                }
            };
            let parse_time = parse_start.elapsed();

            if content.is_empty() {
                return None;
            }

            // Chunk the content
            let chunks: Vec<String> = chunker::chunk_text(&content)
                .into_iter()
                .filter(|c| c.len() >= 50)
                .collect();

            if chunks.is_empty() {
                return None;
            }

            Some(ParsedFile {
                path: path_str.to_string(),
                hash: file_hash,
                is_pdf,
                chunks,
                parse_time,
            })
        })
        .collect();

    // Collect stats from Phase 1
    let total_parse_count = parse_results.len();
    let total_parse_time: Duration = parse_results.iter().map(|r| r.parse_time).sum();
    let pdf_count = parse_results.iter().filter(|r| r.is_pdf).count();
    let pdf_parse_time: Duration = parse_results
        .iter()
        .filter(|r| r.is_pdf)
        .map(|r| r.parse_time)
        .sum();

    println!("Phase 1 complete: {} files parsed", total_parse_count);

    // Phase 2: Flatten, Sort, and Embed (Main thread with manual batching)
    println!("Phase 2: Flattening and sorting chunks for embedding...");

    // Flatten all chunks as indexed string references WITHOUT cloning
    let mut indexed_chunks: Vec<(usize, &str)> = parse_results
        .iter()
        .flat_map(|parsed_file| parsed_file.chunks.iter().map(|s| s.as_str()))
        .enumerate()
        .collect();

    let total_chunks = indexed_chunks.len();
    println!("Embedding {} total chunks using fastembed...", total_chunks);

    // Sort by length to eliminate padding overhead
    indexed_chunks.sort_unstable_by_key(|(_, text)| text.len());

    let sorted_texts: Vec<&str> = indexed_chunks.iter().map(|(_, text)| *text).collect();

    let embed_start = Instant::now();
    let embedder = embedder::Embedder::new().expect("Failed to initialize embedder");

    const BATCH_SIZE: usize = 64;
    let mut sorted_embeddings = Vec::with_capacity(total_chunks);

    let total_batches = (total_chunks + BATCH_SIZE - 1) / BATCH_SIZE;

    // Process the chunks in slices of 256
    for (batch_idx, chunk_slice) in sorted_texts.chunks(BATCH_SIZE).enumerate() {
        println!(
            "  Embedding batch {}/{} ({} chunks)...",
            batch_idx + 1,
            total_batches,
            chunk_slice.len()
        );

        let batch_embeddings = embedder
            .embed_batch(chunk_slice.to_vec())
            .expect("Failed to embed chunk slice");

        sorted_embeddings.extend(batch_embeddings);
    }

    let embed_time = embed_start.elapsed();

    println!(
        "Phase 2 complete: {} chunks embedded in {:.2}s",
        total_chunks,
        embed_time.as_secs_f64()
    );

    // Restore original order by sorting back using the original indices
    let mut indexed_embeddings: Vec<(usize, Vec<f32>)> = indexed_chunks
        .into_iter()
        .map(|(idx, _)| idx)
        .zip(sorted_embeddings)
        .collect();

    indexed_embeddings.sort_unstable_by_key(|(idx, _)| *idx);

    let all_embeddings: Vec<Vec<f32>> =
        indexed_embeddings.into_iter().map(|(_, emb)| emb).collect();

    // Phase 3: Unflatten and Write to DB (Main thread, sequential)
    println!("Phase 3: Writing to database...");

    let mut stats = IndexStats::default();
    stats.parsing_time = total_parse_time;
    stats.pdf_parsing_time = pdf_parse_time;
    stats.embedding_time = embed_time;
    stats.pdf_count = pdf_count;
    stats.other_file_count = total_parse_count - pdf_count;

    let db_start = Instant::now();
    let mut embedding_iter = all_embeddings.into_iter();

    for parsed_file in parse_results {
        // Zip owned chunks with their embeddings (consumes the chunks array)
        let file_embeddings: Vec<(String, Vec<f32>)> = parsed_file
            .chunks
            .into_iter()
            .map(|chunk| {
                let embedding = embedding_iter
                    .next()
                    .expect("Mismatch between chunks and embeddings");
                (chunk, embedding)
            })
            .collect();

        let chunk_count = file_embeddings.len();
        match db.replace_file(&parsed_file.path, &parsed_file.hash, &file_embeddings) {
            Ok(()) => {
                stats.files_indexed += 1;
                println!("Indexed {} ({} chunks)", parsed_file.path, chunk_count);
            }
            Err(err) => {
                eprintln!("Error writing {} to DB: {}", parsed_file.path, err);
                stats.files_errored += 1;
            }
        }
    }
    stats.db_time = db_start.elapsed();
    stats.files_skipped = entries.len() - total_parse_count;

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
    let embedder = embedder::Embedder::new().expect("Failed to initialise embedder");
    let db = db::Database::open().expect("Failed to open database");

    let embeddings = embedder
        .embed_batch(vec![query])
        .expect("Failed to embed query");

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
