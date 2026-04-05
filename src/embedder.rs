use anyhow::Result;
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};

pub struct Embedder {
    model: TextEmbedding,
}

impl Embedder {
    pub fn new() -> Result<Self> {
        let model = TextEmbedding::try_new(
            InitOptions::new(EmbeddingModel::AllMiniLML6V2Q).with_show_download_progress(true),
        )?;

        Ok(Self { model })
    }

    pub fn embed_batch<S: AsRef<str> + Send + Sync>(&self, texts: Vec<S>) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Must be None to avoid the quantization panic
        // Caller is responsible for manually batching to prevent ONNX deadlocks
        let embeddings = self.model.embed(texts, None)?;

        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::Embedder;

    #[test]
    fn test_embedder_generates_correct_dimensions() {
        let embedder = Embedder::new().expect("Failed to init embedder");
        let documents = vec![
            "Hello, World!",
            "This is an example passage.",
            "Another test document.",
        ];

        let embeddings = embedder.embed_batch(documents).expect("Failed to embed");

        assert_eq!(embeddings.len(), 3);
        // AllMiniLML6V2 produces 384-dimensional embeddings
        assert_eq!(embeddings[0].len(), 384);
    }
}
