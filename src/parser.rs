use std::path::Path;

use anyhow::{Context, Result};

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
    std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read text file: {}", path.display()))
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

fn parse_pdf(path: &Path) -> Result<String> {
    pdf_extract::extract_text(path)
        .with_context(|| format!("Failed to extract text from PDF: {}", path.display()))
}
