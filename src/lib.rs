use clap::{Parser, Subcommand};
use ignore::WalkBuilder;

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
    /// Index files in a directory
    Index {
        /// Path to the directory
        path: String,
    },
}

pub fn run(config: Config) {
    match config.command {
        Commands::Index { path } => index(&path),
    }
}

fn index(path: &str) {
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
                            println!("--- {} ---", file_path.display());
                            println!("{}", content);
                        }
                        Err(err) => eprintln!("Error parsing {}: {}", file_path.display(), err),
                    }
                }
            }
            Err(err) => eprintln!("Error: {}", err),
        }
    }
}
