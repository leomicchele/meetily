use super::model::ModelInfo;
use super::{helper, CohereEngine};
use crate::config::DEFAULT_COHERE_MODEL;
use crate::parakeet_engine::parakeet_engine::{is_download_cancelled, CancelDownloadOutcome};
use std::sync::{Arc, OnceLock};
use tauri::{command, AppHandle, Emitter, Manager, Runtime};

static COHERE_ENGINE: OnceLock<Arc<CohereEngine>> = OnceLock::new();

/// Returns the shared engine. Creating it starts no process and loads no model.
pub fn cohere_engine<R: Runtime>(app: &AppHandle<R>) -> Result<Arc<CohereEngine>, String> {
    if let Some(engine) = COHERE_ENGINE.get() {
        return Ok(Arc::clone(engine));
    }
    let app_data_dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Failed to find the app data directory: {e}"))?;
    let engine = CohereEngine::new(app_data_dir.join("models").join("cohere"));
    Ok(Arc::clone(COHERE_ENGINE.get_or_init(|| Arc::new(engine))))
}

/// Stops the helper process if it is running.
pub async fn unload_cohere() {
    if let Some(engine) = COHERE_ENGINE.get() {
        engine.unload().await;
    }
}

fn check_model_name(model_name: &str) -> Result<(), String> {
    if model_name == DEFAULT_COHERE_MODEL {
        Ok(())
    } else {
        Err(format!("Unknown Cohere model '{model_name}'"))
    }
}

fn emit<R: Runtime>(app: &AppHandle<R>, event: &str, payload: serde_json::Value) {
    if let Err(e) = app.emit(event, payload) {
        log::error!("Failed to emit {event}: {e}");
    }
}

#[command]
pub async fn cohere_init<R: Runtime>(app_handle: AppHandle<R>) -> Result<(), String> {
    cohere_engine(&app_handle).map(|_| ())
}

#[command]
pub async fn cohere_get_available_models<R: Runtime>(
    app_handle: AppHandle<R>,
) -> Result<Vec<ModelInfo>, String> {
    Ok(vec![cohere_engine(&app_handle)?.store.info()])
}

#[command]
pub async fn cohere_has_available_models<R: Runtime>(
    app_handle: AppHandle<R>,
) -> Result<bool, String> {
    Ok(cohere_engine(&app_handle)?.is_available())
}

#[command]
pub async fn cohere_is_runtime_available() -> bool {
    helper::find_helper().is_ok()
}

#[command]
pub async fn cohere_download_model<R: Runtime>(
    app_handle: AppHandle<R>,
    model_name: String,
) -> Result<(), String> {
    check_model_name(&model_name)?;
    let engine = cohere_engine(&app_handle)?;
    let result = engine
        .store
        .download(|progress| {
            emit(
                &app_handle,
                "cohere-model-download-progress",
                serde_json::json!({
                    "modelName": model_name,
                    "progress": progress.percent,
                    "downloaded_bytes": progress.downloaded_bytes,
                    "total_bytes": progress.total_bytes,
                    "downloaded_mb": progress.downloaded_mb,
                    "total_mb": progress.total_mb,
                    "speed_mbps": progress.speed_mbps,
                    "status": if progress.percent == 100 { "completed" } else { "downloading" }
                }),
            );
        })
        .await;

    match result {
        Ok(()) => {
            log::info!("Cohere model downloaded and verified");
            emit(
                &app_handle,
                "cohere-model-download-complete",
                serde_json::json!({ "modelName": model_name }),
            );
            Ok(())
        }
        Err(error) if is_download_cancelled(&error) => {
            emit(
                &app_handle,
                "cohere-model-download-progress",
                serde_json::json!({
                    "modelName": model_name,
                    "progress": 0,
                    "status": "cancelled"
                }),
            );
            Ok(())
        }
        Err(error) => {
            let error = format!("{error:#}");
            log::error!("Cohere model download failed: {error}");
            emit(
                &app_handle,
                "cohere-model-download-error",
                serde_json::json!({ "modelName": model_name, "error": error }),
            );
            Err(format!("Failed to download Cohere model: {error}"))
        }
    }
}

#[command]
pub async fn cohere_cancel_download<R: Runtime>(
    app_handle: AppHandle<R>,
    model_name: String,
) -> Result<CancelDownloadOutcome, String> {
    check_model_name(&model_name)?;
    Ok(cohere_engine(&app_handle)?.store.cancel().await)
}

#[command]
pub async fn cohere_delete_model<R: Runtime>(
    app_handle: AppHandle<R>,
    model_name: String,
) -> Result<(), String> {
    check_model_name(&model_name)?;
    if crate::audio::recording_commands::is_recording().await {
        return Err("Cannot delete the model while recording".to_string());
    }
    if crate::audio::import::is_import_in_progress()
        || crate::audio::retranscription::is_retranscription_in_progress()
    {
        return Err("Cannot delete the model while audio is being transcribed".to_string());
    }
    let engine = cohere_engine(&app_handle)?;
    // The running helper keeps the file open, which blocks deletion on Windows.
    engine.unload().await;
    engine
        .store
        .delete()
        .await
        .map_err(|e| format!("Failed to delete Cohere model: {e:#}"))
}
