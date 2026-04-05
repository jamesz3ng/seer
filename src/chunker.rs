const CHUNK_SIZE: usize = 1000;
const CHUNK_OVERLAP: usize = 100;

pub fn chunk_text(text: &str) -> Vec<String> {
    if text.len() <= CHUNK_SIZE {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut start = 0;

    while start < text.len() {
        let end = snap_to_char_boundary(text, (start + CHUNK_SIZE).min(text.len()));

        let split_at = if end < text.len() {
            let search_end = snap_to_char_boundary(text, (end + CHUNK_OVERLAP).min(text.len()));
            text[start..search_end]
                .rfind("\n\n")
                .map(|pos| start + pos + 2)
                .unwrap_or(end)
        } else {
            end
        };

        let split_at = snap_to_char_boundary(text, split_at);

        chunks.push(text[start..split_at].to_string());

        // Calculate next start position with overlap
        let next_start = if split_at > CHUNK_OVERLAP {
            snap_to_char_boundary(text, split_at - CHUNK_OVERLAP)
        } else {
            split_at
        };

        // CRITICAL: Always advance past current position to prevent infinite loop
        // If overlap calculation would move us backwards or stay in place, force forward progress
        if next_start <= start {
            start = split_at;
        } else {
            start = next_start;
        }
    }

    chunks
}

fn snap_to_char_boundary(text: &str, index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    let mut pos = index;
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_small_text_returns_single_chunk() {
        let chunks = chunk_text("hello world");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "hello world");
    }

    #[test]
    fn test_large_text_splits_into_chunks() {
        let text = "a".repeat(2500);
        let chunks = chunk_text(&text);
        assert!(chunks.len() > 1);
    }

    #[test]
    fn test_chunks_have_overlap() {
        let text = "a".repeat(1500);
        let chunks = chunk_text(&text);
        assert!(chunks.len() >= 2, "Expected at least 2 chunks");

        // Verify overlap: the end of chunk[0] should appear at the start of chunk[1]
        // With CHUNK_SIZE=1000 and CHUNK_OVERLAP=100, chunk[0] ends at position 1000
        // and chunk[1] should start at position 900 (1000 - 100)
        let overlap_size = CHUNK_OVERLAP.min(chunks[0].len());
        let chunk0_end = &chunks[0][chunks[0].len() - overlap_size..];
        let chunk1_start = &chunks[1][..overlap_size.min(chunks[1].len())];
        assert_eq!(
            chunk0_end, chunk1_start,
            "Chunks should have overlapping content"
        );
    }

    #[test]
    fn test_utf8_boundary_handling() {
        let text = "héllo ".repeat(200);
        let chunks = chunk_text(&text);
        // Should not panic and should produce valid UTF-8
        for chunk in &chunks {
            chunk.parse::<String>().unwrap();
        }
        assert!(chunks.len() > 1);
    }
}
