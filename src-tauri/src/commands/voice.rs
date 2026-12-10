use std::sync::Arc;

use tauri::{AppHandle, Manager, State};

use crate::audio_toolkit::VadPolicy;
use crate::managers::audio::AudioRecordingManager;
use crate::managers::history::HistoryManager;
use crate::managers::model::ModelManager;
use crate::managers::transcription::TranscriptionManager;
use crate::settings::get_settings;
use crate::voice::corpus::{self, CorpusSentence};
use crate::voice::corrections;
use crate::voice::generator::{self, PackRequest};
use crate::voice::history;
use crate::voice::overview::{build_overview, VoiceOverview};
use crate::voice::packs::{self, Pack, PackSummary};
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
        // Split, source and text come from the backend's own corpus and packs.
        let sentence = packs::resolve_sentence(
            &sentence,
            corpus::general().map_err(|e| e.to_string())?,
            |id| packs::repo(&app).and_then(|r| r.get(id)).ok().flatten(),
        )
        .inspect_err(|_| {
            recorder.rm.cancel_recording_for(VOICE_BINDING_ID);
        })?;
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

/// Deletes a saved sample so its sentence can be read again.
#[tauri::command]
#[specta::specta]
pub fn voice_discard_sample(app: AppHandle, sample_id: String) -> Result<(), String> {
    session(&app)?.discard_sample(&sample_id)
}

#[tauri::command]
#[specta::specta]
pub fn voice_next_general_batch(app: AppHandle) -> Result<Vec<CorpusSentence>, String> {
    let recorded = session(&app)?.recorded_sentence_ids()?;
    let all = corpus::general().map_err(|e| e.to_string())?;
    Ok(corpus::next_batch(all, &recorded))
}

#[tauri::command]
#[specta::specta]
pub fn voice_get_overview(app: AppHandle) -> Result<VoiceOverview, String> {
    let session = session(&app)?;
    let recorded = session.recorded_sentence_ids()?;
    let all = corpus::general().map_err(|e| e.to_string())?;
    let voice_dir = crate::voice::voice_dir(&app).map_err(|e| e.to_string())?;
    let last = history::last(&voice_dir).map_err(|e| e.to_string())?;
    let packs = pack_summaries(&app, &session)?;
    let counts = session.counts()?;
    let show_prompt = crate::voice::overview::show_correction_prompt(
        &counts,
        get_settings(&app).correction_prompt_snoozed_until,
        chrono::Utc::now().timestamp(),
    );
    Ok(build_overview(
        counts,
        all,
        &recorded,
        packs,
        last,
        show_prompt,
    ))
}

/// Saves a corrected history entry as a training sample (source Correction).
/// Errors: `training_running`, `not_found`, `audio_missing`, `audio_unreadable`, `bad_text`, `silent`, `too_loud`.
#[tauri::command]
#[specta::specta]
pub async fn voice_save_correction(
    app: AppHandle,
    history_id: i64,
    corrected_text: String,
) -> Result<VoiceSample, String> {
    // A running job snapshots the samples at start; don't change them under it.
    if app.state::<trainer::TrainerRunner>().is_running() {
        return Err("training_running".to_string());
    }
    let hm = Arc::clone(&app.state::<Arc<HistoryManager>>());
    let entry = hm
        .get_entry_by_id(history_id)
        .await
        .map_err(|e| e.to_string())?
        .ok_or("not_found")?;
    let wav = hm.get_audio_file_path(&entry.file_name);
    tauri::async_runtime::spawn_blocking(move || {
        corrections::save(&*session(&app)?, history_id, &wav, &corrected_text)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Hides the "train more?" prompt for a week.
#[tauri::command]
#[specta::specta]
pub fn voice_snooze_correction_prompt(app: AppHandle) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.correction_prompt_snoozed_until =
        Some(chrono::Utc::now().timestamp() + corrections::SNOOZE_SECS);
    crate::settings::write_settings(&app, settings);
    Ok(())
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

#[derive(serde::Serialize, specta::Type)]
pub struct GpuStatus {
    /// An NVIDIA GPU is present, so the CUDA build can be offered.
    pub has_nvidia: bool,
    /// The user chose to train on it.
    pub use_gpu: bool,
}

/// Whether training can use an NVIDIA GPU, and whether the user turned it on.
#[tauri::command]
#[specta::specta]
pub async fn voice_gpu_status(app: AppHandle) -> Result<GpuStatus, String> {
    tauri::async_runtime::spawn_blocking(move || GpuStatus {
        has_nvidia: trainer::has_nvidia_gpu(),
        use_gpu: get_settings(&app).trainer_use_gpu,
    })
    .await
    .map_err(|e| e.to_string())
}

/// Chooses the GPU (CUDA) or CPU torch build for the next probe and training.
/// Errors: `training_running`.
#[tauri::command]
#[specta::specta]
pub fn voice_set_use_gpu(app: AppHandle, enabled: bool) -> Result<(), String> {
    if app.state::<trainer::TrainerRunner>().is_running() {
        return Err("training_running".to_string());
    }
    let mut settings = get_settings(&app);
    settings.trainer_use_gpu = enabled;
    crate::settings::write_settings(&app, settings);
    Ok(())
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

fn pack_summaries(app: &AppHandle, session: &VoiceSession) -> Result<Vec<PackSummary>, String> {
    let repo = packs::repo(app).map_err(|e| e.to_string())?;
    let all = repo.list().map_err(|e| e.to_string())?;
    let enabled = get_settings(app).voice_enabled_packs;
    Ok(packs::summaries(
        &all,
        &enabled,
        &session.recorded_pack_sentences()?,
    ))
}

#[tauri::command]
#[specta::specta]
pub fn voice_list_packs(app: AppHandle) -> Result<Vec<PackSummary>, String> {
    let session = session(&app)?;
    pack_summaries(&app, &session)
}

/// Trims the generator model name; it must be 1 to 200 characters.
fn validate_generator_model(model: &str) -> Result<String, &'static str> {
    let model = model.trim();
    if model.is_empty() || model.chars().count() > 200 {
        return Err("bad_request");
    }
    Ok(model.to_string())
}

/// Chooses the provider and model the AI pack generator uses. The provider
/// must be one of the post-processing providers, whose keys it reuses.
#[tauri::command]
#[specta::specta]
pub fn voice_set_pack_generator(
    app: AppHandle,
    provider_id: String,
    model: String,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    if !settings
        .post_process_providers
        .iter()
        .any(|p| p.id == provider_id)
    {
        return Err("provider_missing".to_string());
    }
    settings.pack_generator_provider_id = provider_id;
    settings.pack_generator_model = validate_generator_model(&model).map_err(String::from)?;
    crate::settings::write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn voice_set_pack_enabled(app: AppHandle, id: String, enabled: bool) -> Result<(), String> {
    if enabled
        && packs::repo(&app)
            .and_then(|r| r.get(&id))
            .map_err(|e| e.to_string())?
            .is_none()
    {
        return Err("pack_not_found".to_string());
    }
    let mut settings = get_settings(&app);
    settings.voice_enabled_packs.retain(|p| p != &id);
    if enabled {
        settings.voice_enabled_packs.push(id);
    }
    crate::settings::write_settings(&app, settings);
    packs::invalidate_cache();
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn voice_remove_pack(app: AppHandle, id: String) -> Result<(), String> {
    let repo = packs::repo(&app).map_err(|e| e.to_string())?;
    let was_preset = repo
        .get(&id)
        .ok()
        .flatten()
        .is_some_and(|p| p.source == packs::PackSource::Preset);
    repo.remove(&id).map_err(|e| e.to_string())?;
    let mut settings = get_settings(&app);
    if was_preset && !settings.voice_removed_presets.contains(&id) {
        settings.voice_removed_presets.push(id.clone());
    }
    settings.voice_enabled_packs.retain(|p| p != &id);
    crate::settings::write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn voice_export_pack(app: AppHandle, id: String, dest: String) -> Result<(), String> {
    packs::repo(&app)
        .and_then(|r| r.export(&id, std::path::Path::new(&dest)))
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[specta::specta]
pub fn voice_import_pack(app: AppHandle, src: String) -> Result<Pack, String> {
    packs::repo(&app)
        .and_then(|r| r.import(std::path::Path::new(&src)))
        .map_err(|e| e.to_string())
}

/// Generates a pack preview with the configured LLM. Nothing is installed.
#[tauri::command]
#[specta::specta]
pub async fn voice_generate_pack(app: AppHandle, request: PackRequest) -> Result<Pack, String> {
    let settings = get_settings(&app);
    generator::generate_pack(&settings, &request)
        .await
        .map_err(|e| {
            log::warn!("Pack generation failed: {e:?}");
            e.code()
        })
}

/// Installs generated previews only: the source is forced to `Generated`, so this
/// can't install a Preset, Library or Imported pack. Re-validates server-side.
#[tauri::command]
#[specta::specta]
pub fn voice_install_pack(app: AppHandle, mut pack: Pack) -> Result<(), String> {
    pack.source = packs::PackSource::Generated;
    if let Err(e) = packs::validate(&pack) {
        log::warn!("Rejected pack install: {e:?}");
        return Err("bad_request".to_string());
    }
    let repo = packs::repo(&app).map_err(|e| e.to_string())?;
    if repo.get(&pack.id).map_err(|e| e.to_string())?.is_some() {
        return Err("pack_exists".to_string());
    }
    repo.install(&pack).map_err(|e| e.to_string())
}

/// Unrecorded sentences of a pack, ready for `voice_stop_sentence`.
#[tauri::command]
#[specta::specta]
pub fn voice_pack_sentences(app: AppHandle, id: String) -> Result<Vec<PendingSentence>, String> {
    let pack = packs::repo(&app)
        .and_then(|r| r.get(&id))
        .map_err(|e| e.to_string())?
        .ok_or("not_found")?;
    let recorded = session(&app)?
        .recorded_pack_sentences()?
        .remove(&id)
        .unwrap_or_default();
    Ok(packs::pending_sentences(&pack, &recorded))
}

#[cfg(test)]
mod generator_model_tests {
    use super::validate_generator_model;

    #[test]
    fn trims_and_accepts() {
        assert_eq!(
            validate_generator_model("  llama3.2:3b ").unwrap(),
            "llama3.2:3b"
        );
    }

    #[test]
    fn rejects_empty_and_blank() {
        assert_eq!(validate_generator_model(""), Err("bad_request"));
        assert_eq!(validate_generator_model("   "), Err("bad_request"));
    }

    #[test]
    fn rejects_too_long() {
        assert!(validate_generator_model(&"a".repeat(200)).is_ok());
        assert_eq!(
            validate_generator_model(&"a".repeat(201)),
            Err("bad_request")
        );
    }
}
