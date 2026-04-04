# AGENTS.md - Seer Development Guide

## Project Overview
Seer is a CLI semantic search engine written in Rust.
It walks directories, extracts text from files, and prepares content for embedding models.
It's a CLI tool for now. The intention of this is to implement a Tauri layer on top of this that accesses the commands/features here as an backend layer. So take into account the long term goal as we will implement a Tauri layer on top of this.

## Build/Lint/Test Commands

```bash
# Build
cargo build

# Run
cargo run -- <command> [args]
cargo run -- index .

# Check (fast compile check, no binary output)
cargo check

# Format code
cargo fmt

# Lint
cargo clippy

# Run all tests
cargo test

# Run a single test by name
cargo test test_name_here

# Run tests with stdout output (useful for debug prints)
cargo test -- --nocapture

# Run tests for a specific module
cargo test module_name::

# Build release binary
cargo build --release
```

## Project Structure
```
src/
├── main.rs      # Thin binary entry point - parses CLI, calls lib::run()
└── lib.rs       # Core library - Config, Commands, business logic
```

## Code Style Guidelines

### Imports
- Group imports: std::, external crates, then internal modules
- Sort imports alphabetically within each group
- Use `use clap::{Parser, Subcommand};` style for multiple imports from same crate

### Formatting
- Always run `cargo fmt` before committing
- Use 4-space indentation (Rust default)
- Max line length: 100 characters

### Naming Conventions
- `snake_case` for variables, functions, modules, fields
- `PascalCase` for structs, enums, traits
- Avoid abbreviations; use expressive names (`file_path` not `fp`)

### Types
- Use `&str` for string parameters (borrowed), `String` for owned data
- Use `Result<T, E>` for fallible operations
- Use `Option<T>` for nullable values
- Derive `Debug` on all public structs/enums

### Error Handling
- Use `anyhow::Result` for application-level errors
- Use `?` operator for error propagation
- Use `eprintln!()` for non-fatal runtime errors (e.g., walker errors)
- Never use `.unwrap()` in production code; use `.expect("reason")` if necessary
- Handle partial failures gracefully (e.g., skip unreadable files during walk)

### Clap CLI Patterns
- Use `#[derive(Parser)]` for main config struct
- Use `#[derive(Subcommand)]` for command enum
- Positional args for targets (file paths)
- Flags (`#[arg(short, long)]`) for optional settings
- Doc comments (`///`) become help text automatically

### Architecture
- Keep `main.rs` minimal - only CLI parsing and `run()` call. `main.rs` will be owned by Tauri when we get to implementing that.
- Put all logic in `lib.rs` (or future modules like `parser.rs`, `embedder.rs`)
- Use `pub` only for items needed by `main.rs` or external crates
- Private helper functions stay module-scoped

### Git
- Write concise, imperative commit messages (e.g., "add text extraction for PDFs")
- Don't commit `target/` directory (in .gitignore)
- Run `cargo fmt && cargo clippy` before committing
