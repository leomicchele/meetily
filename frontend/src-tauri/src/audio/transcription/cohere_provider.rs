// audio/transcription/cohere_provider.rs
//
// Cohere Transcribe provider implementation.

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use crate::cohere_engine::{live_language, CohereEngine};
use async_trait::async_trait;
use std::sync::Arc;

/// Used for live recording; import and retranscription call the engine directly.
pub struct CohereProvider {
    engine: Arc<CohereEngine>,
}

impl CohereProvider {
    pub fn new(engine: Arc<CohereEngine>) -> Self {
        Self { engine }
    }
}

#[async_trait]
impl TranscriptionProvider for CohereProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        language: Option<String>,
    ) -> std::result::Result<TranscriptResult, TranscriptionError> {
        let language = live_language(language);
        let text = self.engine.transcribe(&audio, language.as_deref()).await?;
        Ok(TranscriptResult {
            text,
            confidence: None, // The helper reports no confidence
            is_partial: false,
        })
    }

    async fn is_model_loaded(&self) -> bool {
        self.engine.is_available()
    }

    async fn get_current_model(&self) -> Option<String> {
        self.engine
            .is_available()
            .then(|| crate::config::DEFAULT_COHERE_MODEL.to_string())
    }

    fn provider_name(&self) -> &'static str {
        "Cohere Transcribe"
    }
}
