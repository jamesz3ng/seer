use std::path::Path;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result};
use pdfium_render::prelude::*;

/// Serialize PDF parsing — pdfium's C library is not truly safe for concurrent access
/// despite the `thread_safe` feature flag.
static PDF_LOCK: Mutex<()> = Mutex::new(());

/// Global Pdfium instance - initialized once on first use, then reused.
/// This avoids the overhead of loading the library for each PDF file.
static PDFIUM: OnceLock<Result<Pdfium, String>> = OnceLock::new();

/// Get or initialize the global Pdfium instance.
/// Attempts to bind to a local library first (in current directory or executable directory),
/// then falls back to system library.
fn get_pdfium() -> Result<&'static Pdfium> {
    let result = PDFIUM.get_or_init(|| {
        // Try to find pdfium library in common locations
        let bindings = Pdfium::bind_to_library(Pdfium::pdfium_platform_library_name_at_path("./"))
            .or_else(|_| {
                // Try executable directory
                if let Ok(exe_path) = std::env::current_exe() {
                    if let Some(exe_dir) = exe_path.parent() {
                        if let Ok(bindings) = Pdfium::bind_to_library(
                            Pdfium::pdfium_platform_library_name_at_path(exe_dir),
                        ) {
                            return Ok(bindings);
                        }
                    }
                }
                // Fall back to system library
                Pdfium::bind_to_system_library()
            });

        match bindings {
            Ok(b) => Ok(Pdfium::new(b)),
            Err(e) => Err(format!(
                "Failed to bind to Pdfium library: {:?}. \
                Please ensure libpdfium.dylib (macOS), libpdfium.so (Linux), \
                or pdfium.dll (Windows) is in the current directory or system path.",
                e
            )),
        }
    });

    match result {
        Ok(pdfium) => Ok(pdfium),
        Err(e) => anyhow::bail!("Cannot find pdfium library: {}", e),
    }
}

pub fn parse_file(path: &Path) -> Result<String> {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_lowercase();

    match extension.as_str() {
        "txt" | "md" => parse_text(path),
        "csv" => parse_csv(path),
        "pdf" => parse_pdf(path),
        _ => anyhow::bail!("Unsupported file extension: {}", extension),
    }
}

pub fn is_supported(path: &Path) -> bool {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_lowercase();

    matches!(extension.as_str(), "txt" | "md" | "csv" | "pdf")
}

fn parse_text(path: &Path) -> Result<String> {
    match std::fs::read_to_string(path) {
        Ok(content) => Ok(content),
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            // Non-UTF8 file - return empty string to signal skip
            Ok(String::new())
        }
        Err(e) => Err(e).with_context(|| format!("Failed to read file: {}", path.display())),
    }
}

fn parse_csv(path: &Path) -> Result<String> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open CSV file: {}", path.display()))?;

    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_reader(file);

    let headers = reader
        .headers()
        .with_context(|| "Failed to read CSV headers")?
        .clone();

    let mut result = String::new();

    for row_result in reader.records() {
        let record = row_result.with_context(|| "Failed to read CSV record")?;
        let mut row_parts = Vec::new();

        for (i, field) in record.iter().enumerate() {
            if let Some(header) = headers.get(i) {
                row_parts.push(format!("{}: {}", header.trim(), field.trim()));
            } else {
                row_parts.push(field.trim().to_string());
            }
        }

        result.push_str(&row_parts.join(", "));
        result.push('\n');
    }

    Ok(result)
}

/// Parse PDF using PDFium (Google's PDF library from Chromium).
/// Much faster than pure-Rust PDF libraries, especially for large documents.
fn parse_pdf(path: &Path) -> Result<String> {
    let _guard = PDF_LOCK.lock().unwrap();
    let pdfium = get_pdfium()?;

    let document = pdfium
        .load_pdf_from_file(path, None)
        .map_err(|e| anyhow::anyhow!("Failed to load PDF '{}': {:?}", path.display(), e))?;

    let mut text = String::new();

    for page in document.pages().iter() {
        match page.text() {
            Ok(page_text) => {
                text.push_str(&page_text.all());
                text.push('\n');
            }
            Err(e) => {
                // Log but continue - some pages may have issues but we want to extract what we can
                eprintln!(
                    "Warning: Failed to extract text from a page in '{}': {:?}",
                    path.display(),
                    e
                );
            }
        }
    }

    Ok(text)
}
