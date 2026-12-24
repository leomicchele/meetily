//! Cohere Transcribe engine.
//!
//! Inference runs in the separate `transcribe-helper` process, so a native crash
//! never takes the app down and stopping the process releases its GPU memory.
//!
//! - `model`: the model file on disk and its download
//! - `helper`: the process that runs inference
//! - `commands`: Tauri commands and the shared engine instance

pub mod commands;
pub mod helper;
pub mod model;

use crate::audio::transcription::TranscriptionError;
use crate::config::DEFAULT_COHERE_MODEL;
use crate::parakeet_engine::ModelStatus;
use helper::HelperClient;
use model::ModelStore;
use std::path::PathBuf;

const SUPPORTED_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// 100 ms at 16 kHz. Import and retranscription skip anything shorter as well.
const MIN_SAMPLES: usize = 1600;

/// Maps a language preference to a helper language, where `None` means automatic.
pub fn resolve_language(language: Option<&str>) -> Result<Option<&str>, TranscriptionError> {
    match language {
        None | Some("") | Some("auto") => Ok(None),
        Some(code) if SUPPORTED_LANGUAGES.contains(&code) => Ok(Some(code)),
        Some(other) => Err(TranscriptionError::UnsupportedLanguage(other.to_string())),
    }
}

/// Live recording shares one stored preference with the other engines, so a
/// language that only they support means automatic detection here.
pub fn live_language(preference: Option<String>) -> Option<String> {
    preference.filter(|language| resolve_language(Some(language.as_str())).is_ok())
}

pub struct CohereEngine {
    store: ModelStore,
    client: HelperClient,
}

impl CohereEngine {
    pub fn new(model_dir: PathBuf) -> Self {
        Self {
            store: ModelStore::new(model_dir),
            client: HelperClient::new(),
        }
    }

    fn model_path(&self) -> Result<PathBuf, TranscriptionError> {
        let problem = match self.store.status() {
            ModelStatus::Available => return Ok(self.store.path()),
            ModelStatus::Downloading { progress } => {
                format!("is still downloading ({progress}%). Please wait for it to finish.")
            }
            ModelStatus::Missing => {
                "is not downloaded. Please download it from the settings.".to_string()
            }
            ModelStatus::Corrupted { .. } | ModelStatus::Error(_) => {
                "is corrupted. Please delete it and download it again from the settings."
                    .to_string()
            }
        };
        Err(TranscriptionError::EngineFailed(format!(
            "Model '{DEFAULT_COHERE_MODEL}' {problem}"
        )))
    }

    /// Checks everything that can fail before the model has to be loaded.
    pub fn check_ready(
        &self,
        model: Option<&str>,
        language: Option<&str>,
    ) -> Result<PathBuf, TranscriptionError> {
        if let Some(model) = model.filter(|m| !m.is_empty() && *m != DEFAULT_COHERE_MODEL) {
            return Err(TranscriptionError::EngineFailed(format!(
                "Unknown Cohere model '{model}'"
            )));
        }
        resolve_language(language)?;
        let path = self.model_path()?;
        helper::find_helper().map_err(engine_failed)?;
        Ok(path)
    }

    /// Validates the request and loads the model.
    pub async fn prepare(
        &self,
        model: Option<&str>,
        language: Option<&str>,
    ) -> Result<(), TranscriptionError> {
        let path = self.check_ready(model, language)?;
        self.client.load(&path).await.map_err(engine_failed)
    }

    /// Transcribes 16 kHz mono audio. Silence yields an empty string.
    pub async fn transcribe(
        &self,
        audio: &[f32],
        language: Option<&str>,
    ) -> Result<String, TranscriptionError> {
        let language = resolve_language(language)?;
        if audio.len() < MIN_SAMPLES {
            return Ok(String::new());
        }
        let path = self.model_path()?;
        let text = self
            .client
            .transcribe(&path, audio, language)
            .await
            .map_err(engine_failed)?;
        Ok(text.trim().to_string())
    }

    /// The helper reloads the model on demand, even after a crash, so having the
    /// model on disk is what decides whether the engine can be used.
    pub fn is_available(&self) -> bool {
        matches!(self.store.status(), ModelStatus::Available)
    }

    /// Stops the helper process, which frees its memory.
    pub async fn unload(&self) {
        self.client.stop().await;
    }
}

fn engine_failed(error: anyhow::Error) -> TranscriptionError {
    TranscriptionError::EngineFailed(format!("{error:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_and_supported_languages_are_accepted() {
        for automatic in [None, Some("auto"), Some("")] {
            assert_eq!(resolve_language(automatic).unwrap(), None);
        }
        for code in "ar de el en es fr it ja ko nl pl pt vi zh".split(' ') {
            assert_eq!(resolve_language(Some(code)).unwrap(), Some(code));
        }
    }

    #[test]
    fn other_languages_are_rejected_by_name() {
        for code in ["auto-translate", "ru", "sv", "english"] {
            let error = resolve_language(Some(code)).unwrap_err();
            assert!(matches!(&error, TranscriptionError::UnsupportedLanguage(l) if l == code));
            assert_eq!(
                error.to_string(),
                format!("Language '{code}' is not supported by this provider")
            );
        }
    }

    #[test]
    fn live_recording_falls_back_to_automatic_detection() {
        let live = |language: &str| live_language(Some(language.to_string()));
        assert_eq!(live("es").as_deref(), Some("es"));
        assert_eq!(live("ru"), None);
        assert_eq!(live("auto-translate"), None);
        assert_eq!(live_language(None), None);
    }

    #[tokio::test]
    async fn requests_are_rejected_before_the_helper_is_needed() {
        let dir = tempfile::tempdir().unwrap();
        let engine = CohereEngine::new(dir.path().to_path_buf());
        let error = |result: Result<PathBuf, TranscriptionError>| result.unwrap_err().to_string();

        assert!(!engine.is_available());
        assert!(error(engine.check_ready(Some("large-v3"), None)).contains("Unknown Cohere model"));
        assert!(error(engine.check_ready(None, Some("ru"))).contains("'ru' is not supported"));
        assert!(error(engine.check_ready(Some(DEFAULT_COHERE_MODEL), Some("es")))
            .contains("is not downloaded"));
        let silence = vec![0.0; 16_000];
        assert!(engine.transcribe(&silence, None).await.is_err());
        assert_eq!(engine.transcribe(&silence[..100], None).await.unwrap(), "");
    }
}
