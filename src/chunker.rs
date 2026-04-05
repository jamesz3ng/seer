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

        let next_start = if split_at > CHUNK_OVERLAP {
            snap_to_char_boundary(text, split_at - CHUNK_OVERLAP)
        } else {
            split_at
        };

        start = next_start;
        if start >= split_at {
            start = split_at;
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
        assert!(chunks.len() >= 2);
        let first_end = chunks[0].len();
        assert!(chunks[1].len() > first_end - CHUNK_OVERLAP);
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
