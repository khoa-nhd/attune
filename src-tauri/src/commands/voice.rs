use std::sync::Arc;

use tauri::{AppHandle, Manager, State};

use crate::audio_toolkit::VadPolicy;
use crate::managers::audio::AudioRecordingManager;
use crate::managers::model::ModelManager;
use crate::managers::transcription::TranscriptionManager;
use crate::settings::get_settings;
use crate::voice::corpus::{self, CorpusSentence};
use crate::voice::history;
use crate::voice::overview::{build_overview, VoiceOverview};
use crate::voice::session::{
    PendingSentence, Recorder, SentenceResult, VoiceSession, VOICE_BINDING_ID,
};
use crate::voice::store::VoiceSample;
use crate::voice::trainer::{self, ProbeResult};

/// Drives the shared microphone for the voice flow. Unlike dictation it
/// shows no overlay, plays no sounds and never pastes.
struct AppRecorder<'a> {
    app: &'a AppHandle,
    rm: Arc<AudioRecordingManager>,
}

impl<'a> AppRecorder<'a> {
    fn new(app: &'a AppHandle) -> Self {
        Self {
            app,
            rm: Arc::clone(&app.state::<Arc<AudioRecordingManager>>()),
        }
    }
}

impl Recorder for AppRecorder<'_> {
    fn start(&self) -> anyhow::Result<()> {
        // Same policy choice as push-to-talk dictation (actions.rs).
        let settings = get_settings(self.app);
        let streaming = self
            .app
            .state::<Arc<ModelManager>>()
            .get_model_info(&settings.selected_model)
            .map(|m| m.supports_streaming)
            .unwrap_or(false);
        let policy = if !settings.vad_enabled {
            VadPolicy::Disabled
        } else if streaming {
            VadPolicy::Streaming
        } else {
            VadPolicy::Offline
        };
        // The readiness handle is only a first-sample notification; dropping it is harmless.
        self.rm.try_start_recording(VOICE_BINDING_ID, policy)?;
        Ok(())
    }

    fn stop(&self) -> Option<Vec<f32>> {
        let generation = self.rm.cancel_generation();
        self.rm.stop_recording(VOICE_BINDING_ID, generation)
    }

    fn last_input_silent(&self) -> bool {
        self.rm.last_input_silent()
    }
}

fn session(app: &AppHandle) -> Result<State<'_, VoiceSession>, String> {
    app.try_state::<VoiceSession>()
        .ok_or_else(|| "voice_unavailable".to_string())
}

#[tauri::command]
#[specta::specta]
pub fn voice_start_sentence(app: AppHandle) -> Result<(), String> {
    session(&app)?.start(&AppRecorder::new(&app))
}

/// Stops the take, transcribes it and applies the quality check. Returns
/// `Err("no_model")` (saving nothing) when no model is selected or loadable.
#[tauri::command]
#[specta::specta]
pub async fn voice_stop_sentence(
    app: AppHandle,
    sentence: PendingSentence,
) -> Result<SentenceResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let session = session(&app)?;
        let recorder = AppRecorder::new(&app);
        if get_settings(&app).selected_model.is_empty() {
            recorder.rm.cancel_recording_for(VOICE_BINDING_ID);
            return Err("no_model".to_string());
        }
        let tm = Arc::clone(&app.state::<Arc<TranscriptionManager>>());
        session.finish(&recorder, sentence, |audio| {
            // Starts a background load if needed; `transcribe` waits for it.
            tm.initiate_model_load(false);
            tm.transcribe(audio).map_err(|e| {
                if tm.is_model_loaded() {
                    e.to_string()
                } else {
                    "no_model".to_string()
                }
            })
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
#[specta::specta]
pub fn voice_resolve_pending(
    app: AppHandle,
    pending_id: String,
    keep: bool,
) -> Result<Option<VoiceSample>, String> {
    session(&app)?.resolve(&pending_id, keep)
}

/// Cancels an in-progress voice recording; nothing is saved.
#[tauri::command]
#[specta::specta]
pub async fn voice_cancel_sentence(app: AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        AppRecorder::new(&app)
            .rm
            .cancel_recording_for(VOICE_BINDING_ID);
        session(&app)?.clear_pending();
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
#[specta::specta]
pub fn voice_sample_path(app: AppHandle, sample_id: String) -> Result<String, String> {
    session(&app)?.sample_path(&sample_id)
}

#[tauri::command]
#[specta::specta]
pub fn voice_next_general_batch(app: AppHandle) -> Result<Vec<CorpusSentence>, String> {
    let recorded = session(&app)?.recorded_sentence_ids()?;
    let path = corpus::general_path(&app).map_err(|e| e.to_string())?;
    let all = corpus::load_general(&path).map_err(|e| e.to_string())?;
    Ok(corpus::next_batch(&all, &recorded))
}

#[tauri::command]
#[specta::specta]
pub fn voice_get_overview(app: AppHandle) -> Result<VoiceOverview, String> {
    let session = session(&app)?;
    let recorded = session.recorded_sentence_ids()?;
    let path = corpus::general_path(&app).map_err(|e| e.to_string())?;
    let all = corpus::load_general(&path).map_err(|e| e.to_string())?;
    let voice_dir = crate::voice::voice_dir(&app).map_err(|e| e.to_string())?;
    let last = history::last(&voice_dir).map_err(|e| e.to_string())?;
    Ok(build_overview(session.counts()?, &all, &recorded, last))
}

/// Checks the machine and estimates training time for the recorded samples.
/// `Err("uv_missing")` when `uv` isn't installed.
#[tauri::command]
#[specta::specta]
pub async fn voice_probe(app: AppHandle) -> Result<ProbeResult, String> {
    tauri::async_runtime::spawn_blocking(move || trainer::probe(&app))
        .await
        .map_err(|e| e.to_string())?
}

/// Starts training in the background; `tier` is `small_en` or `base_en`.
/// Progress and the result arrive as `voice-trainer-event`.
#[tauri::command]
#[specta::specta]
pub async fn voice_start_training(app: AppHandle, tier: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || trainer::start(&app, &tier))
        .await
        .map_err(|e| e.to_string())?
}

/// Asks the running job to stop; it is killed if still running after 10 s.
#[tauri::command]
#[specta::specta]
pub async fn voice_cancel_training(app: AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || trainer::cancel(&app))
        .await
        .map_err(|e| e.to_string())?
}
