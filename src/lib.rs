use clap::{Parser, Subcommand};
use ignore::WalkBuilder;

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

pub fn run(config: Config) {
    match config.command {
        Commands::Index { path } => index(&path),
        Commands::Search { query } => search(&query),
        Commands::DeleteDb { confirm } => delete_db(confirm),
    }
}

fn index(path: &str) {
    let start = std::time::Instant::now();

    let mut embedder = embedder::Embedder::new().expect("Failed to initialise embedder");
    let db = db::Database::open().expect("Failed to open database");

    const BATCH_SIZE: usize = 32;
    let mut batch: Vec<(String, String, String)> = Vec::with_capacity(BATCH_SIZE);

    let mut files_indexed = 0;
    let mut files_skipped = 0;
    let mut files_errored = 0;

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

        let content = match parser::parse_file(file_path) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("Error parsing {}: {}", file_path.display(), err);
                files_errored += 1;
                continue;
            }
        };

        let content_hash = hash_content(&content);
        let path_str = file_path.to_str().unwrap_or("");

        match db.needs_reindex(path_str, &content_hash) {
            Ok(false) => {
                files_skipped += 1;
                continue;
            }
            Ok(true) => {}
            Err(err) => {
                eprintln!("Error checking reindex for {}: {}", path_str, err);
                files_errored += 1;
                continue;
            }
        }

        batch.push((path_str.to_string(), content, content_hash));

        if batch.len() >= BATCH_SIZE {
            match flush_batch(&mut embedder, &db, &mut batch) {
                Ok(count) => files_indexed += count,
                Err(err) => eprintln!("Error flushing batch: {}", err),
            }
        }
    }

    if !batch.is_empty() {
        match flush_batch(&mut embedder, &db, &mut batch) {
            Ok(count) => files_indexed += count,
            Err(err) => eprintln!("Error flushing batch: {}", err),
        }
    }

    let elapsed = start.elapsed();
    println!("\nIndexed in {:.2}s", elapsed.as_secs_f64());
    println!("  Indexed/updated: {}", files_indexed);
    println!("  Skipped (unchanged): {}", files_skipped);
    println!("  Errored: {}", files_errored);
}

fn flush_batch(
    embedder: &mut embedder::Embedder,
    db: &db::Database,
    batch: &mut Vec<(String, String, String)>,
) -> anyhow::Result<usize> {
    let texts: Vec<&str> = batch
        .iter()
        .map(|(_, content, _)| content.as_str())
        .collect();
    let embeddings = embedder.embed(texts)?;

    let entries: Vec<(String, String, Vec<f32>)> = batch
        .drain(..)
        .zip(embeddings)
        .map(|((path, _, hash), embedding)| (path, hash, embedding))
        .collect();

    let count = db.batch_insert(&entries)?;

    println!("Flushed {} files", count);
    Ok(count)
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
        )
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
