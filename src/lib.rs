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
    Index { path: String },

    Search { query: String },
}

pub fn run(config: Config) {
    match config.command {
        Commands::Index { path } => index(&path),
        Commands::Search { query } => search(&query),
    }
}

fn index(path: &str) {
    let start = std::time::Instant::now();

    let mut embedder = embedder::Embedder::new().expect("Failed to initialise embedder");
    let db = db::Database::open().expect("Failed to open database");

    let walker = WalkBuilder::new(path).build();
    for result in walker {
        match result {
            Ok(entry) => {
                if entry.file_type().is_some_and(|ft| ft.is_file()) {
                    let file_path = entry.path();
                    if !parser::is_supported(file_path) {
                        continue;
                    }

                    match parser::parse_file(file_path) {
                        Ok(content) => {
                            let content_hash = hash_content(&content);

                            if !db
                                .needs_reindex(file_path.to_str().unwrap_or(""), &content_hash)
                                .expect("Failed to check reindex status")
                            {
                                continue;
                            }

                            let embeddings = embedder
                                .embed(vec![&content])
                                .expect("Failed to embed content");

                            let embedding = &embeddings[0];
                            let path_str = file_path.to_str().unwrap_or("");

                            if db
                                .get_by_path(path_str)
                                .expect("Failed to query database")
                                .is_some()
                            {
                                db.update(path_str, &content_hash, embedding)
                                    .expect("Failed to update document");
                            } else {
                                db.insert(path_str, &content_hash, embedding)
                                    .expect("Failed to insert document");
                            }

                            println!("Indexed: {}", file_path.display());
                        }
                        Err(err) => eprintln!("Error parsing {}: {}", file_path.display(), err),
                    }
                }
            }
            Err(err) => eprintln!("Error: {}", err),
        }
    }

    let elapsed = start.elapsed();
    println!("Indexed in {:.2}", elapsed.as_secs_f64());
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
