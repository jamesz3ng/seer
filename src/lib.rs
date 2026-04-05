use std::collections::HashMap;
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

struct FileParseResult {
    path: String,
    hash: String,
    is_pdf: bool,
    chunks: Vec<String>,
    parse_time: Duration,
}

struct EmbedWorkItem {
    path: String,
    hash: String,
    is_pdf: bool,
    text: String,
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

    // Phase 2: Parallel parse + chunk (I/O bound)
    let parse_results: Vec<FileParseResult> = entries
        .par_iter()
        .filter_map(|entry| {
            let file_path = entry.path();
            let path_str = file_path.to_str()?;

            let is_pdf = file_path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("pdf"))
                .unwrap_or(false);

            let file_hash = match hash_file_bytes(file_path) {
                Ok(h) => h,
                Err(err) => {
                    eprintln!("Error reading {}: {}", path_str, err);
                    return None;
                }
            };

            match db.needs_reindex(path_str, &file_hash) {
                Ok(false) => return None,
                Ok(true) => {}
                Err(err) => {
                    eprintln!("Error checking reindex for {}: {}", path_str, err);
                    return None;
                }
            }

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

            let chunks: Vec<String> = chunker::chunk_text(&content)
                .into_iter()
                .filter(|c| c.len() >= 50)
                .collect();

            if chunks.is_empty() {
                return None;
            }

            Some(FileParseResult {
                path: path_str.to_string(),
                hash: file_hash,
                is_pdf,
                chunks,
                parse_time,
            })
        })
        .collect();

    // Phase 3: Flatten + parallel embed (CPU bound)
    const EMBED_BATCH_SIZE: usize = 64;

    let total_parse_count = parse_results.len();
    let total_parse_time: Duration = parse_results.iter().map(|r| r.parse_time).sum();
    let pdf_count = parse_results.iter().filter(|r| r.is_pdf).count();
    let pdf_parse_time: Duration = parse_results
        .iter()
        .filter(|r| r.is_pdf)
        .map(|r| r.parse_time)
        .sum();

    let all_chunks: Vec<EmbedWorkItem> = parse_results
        .into_iter()
        .flat_map(|r| {
            let path = r.path.clone();
            let hash = r.hash.clone();
            let is_pdf = r.is_pdf;
            r.chunks.into_iter().map(move |text| EmbedWorkItem {
                path: path.clone(),
                hash: hash.clone(),
                is_pdf,
                text,
            })
        })
        .collect();

    let embed_start = Instant::now();
    let mut embedder = embedder::Embedder::new().expect("Failed to init embedder");
    let mut embedded_chunks: Vec<(String, String, bool, String, Vec<f32>)> = Vec::new();

    for chunk_batch in all_chunks.chunks(EMBED_BATCH_SIZE) {
        let texts: Vec<&str> = chunk_batch.iter().map(|c| c.text.as_str()).collect();
        let embeddings = embedder.embed(texts).expect("Failed to embed chunks");
        for (item, emb) in chunk_batch.iter().zip(embeddings) {
            embedded_chunks.push((
                item.path.clone(),
                item.hash.clone(),
                item.is_pdf,
                item.text.clone(),
                emb,
            ));
        }
    }
    let embed_time = embed_start.elapsed();

    // Phase 4: Group by file + sequential DB write
    let mut by_file: HashMap<String, (String, bool, Vec<(String, Vec<f32>)>)> = HashMap::new();
    for (path, hash, is_pdf, text, embedding) in embedded_chunks {
        by_file
            .entry(path)
            .or_insert_with(|| (hash, is_pdf, Vec::new()))
            .2
            .push((text, embedding));
    }

    let mut stats = IndexStats::default();
    stats.parsing_time = total_parse_time;
    stats.pdf_parsing_time = pdf_parse_time;
    stats.embedding_time = embed_time;
    stats.pdf_count = pdf_count;
    stats.other_file_count = total_parse_count - pdf_count;

    let db_start = Instant::now();
    for (path, (hash, _is_pdf, chunks)) in by_file {
        let chunk_count = chunks.len();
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
