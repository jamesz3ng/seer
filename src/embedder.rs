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

    pub fn embed(&mut self, texts: Vec<&str>) -> Result<Vec<Vec<f32>>> {
        let embeddings = self.model.embed(texts, None)?;
        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::Embedder;

    #[test]
    fn test_embedder_generates_correct_dimensions() {
        let mut embedder = Embedder::new().expect("Failed to init embedder");
        let documents = vec![
            "passage: Hello, World!",
            "query: Hello, World!",
            "passage: This is an example passage.",
            "fastembed-rs is licensed under Apache 2.0",
        ];

        let embeddings = embedder.embed(documents).expect("Failed to embed");

        assert_eq!(embeddings.len(), 4);
        assert_eq!(embeddings[0].len(), 384);
    }
}
