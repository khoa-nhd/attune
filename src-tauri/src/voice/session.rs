use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use specta::Type;

use super::quality::{assess, QualityVerdict};
use super::store::{SampleSource, Split, VoiceSample, VoiceStore};

/// Binding id the voice flow records under, kept apart from dictation.
pub const VOICE_BINDING_ID: &str = "voice_training";

/// The recorder delivers 16 kHz mono f32 (`WHISPER_SAMPLE_RATE` in managers/audio.rs).
pub const SAMPLE_RATE: u32 = 16_000;

/// Error text when dictation (or another take) already holds the microphone.
pub const ERR_ALREADY_RECORDING: &str = "already_recording";

/// Error text when a session lock was poisoned by a panic elsewhere.
pub const ERR_UNAVAILABLE: &str = "voice_unavailable";

type PendingMap = HashMap<String, (PendingSentence, Vec<f32>)>;

/// What the session needs from the microphone.
pub trait Recorder {
    fn start(&self) -> anyhow::Result<()>;
    fn stop(&self) -> Option<Vec<f32>>;
    fn last_input_silent(&self) -> bool;
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct PendingSentence {
    pub sentence_id: Option<String>,
    pub text: String,
    pub source: SampleSource,
    pub split: Split,
}

#[derive(Serialize, Clone, Debug, PartialEq, Type)]
pub struct SentenceResult {
    pub verdict: QualityVerdict,
    pub transcript: String,
    pub sample: Option<VoiceSample>,
    pub pending_id: Option<String>,
}

/// Owns the one `VoiceStore` (so `profile.json` is never written concurrently)
/// and the clips awaiting the user's confirmation.
pub struct VoiceSession {
    /// Same directory as the store's, kept outside the lock for file writes.
    root: std::path::PathBuf,
    store: Mutex<VoiceStore>,
    pending: Mutex<PendingMap>,
}

impl VoiceSession {
    pub fn new(store: VoiceStore) -> Self {
        Self {
            root: store.root().to_path_buf(),
            store: Mutex::new(store),
            pending: Mutex::new(HashMap::new()),
        }
    }

    fn store(&self) -> Result<MutexGuard<'_, VoiceStore>, String> {
        self.store.lock().map_err(|_| ERR_UNAVAILABLE.to_string())
    }

    fn pending(&self) -> Result<MutexGuard<'_, PendingMap>, String> {
        self.pending.lock().map_err(|_| ERR_UNAVAILABLE.to_string())
    }

    pub fn start(&self, recorder: &impl Recorder) -> Result<(), String> {
        recorder.start().map_err(|e| {
            if e.to_string().contains("Already recording") {
                ERR_ALREADY_RECORDING.to_string()
            } else {
                e.to_string()
            }
        })
    }

    /// Stops the recorder, transcribes, and acts on the quality verdict:
    /// Accept saves, Confirm parks the clip, Reject drops it.
    pub fn finish(
        &self,
        recorder: &impl Recorder,
        sentence: PendingSentence,
        transcribe: impl FnOnce(Vec<f32>) -> Result<String, String>,
    ) -> Result<SentenceResult, String> {
        let audio = recorder.stop().ok_or("no_audio")?;
        let input_silent = recorder.last_input_silent();
        let transcript = transcribe(audio.clone())?;
        let verdict = assess(
            &audio,
            SAMPLE_RATE,
            input_silent,
            &sentence.text,
            &transcript,
        );

        let (sample, pending_id) = match verdict {
            QualityVerdict::Accept => (Some(self.save(&sentence, &audio)?), None),
            QualityVerdict::Confirm { .. } => {
                let id = new_pending_id();
                self.pending()?.insert(id.clone(), (sentence, audio));
                (None, Some(id))
            }
            QualityVerdict::Reject { .. } => (None, None),
        };
        Ok(SentenceResult {
            verdict,
            transcript,
            sample,
            pending_id,
        })
    }

    /// Settles a Confirm clip: keep saves it, otherwise it is dropped.
    /// Drops every clip awaiting confirmation.
    pub fn clear_pending(&self) {
        if let Ok(mut pending) = self.pending.lock() {
            pending.clear();
        }
    }

    /// Settles a Confirm clip: keep saves it, otherwise it is dropped.
    pub fn resolve(&self, pending_id: &str, keep: bool) -> Result<Option<VoiceSample>, String> {
        let (sentence, audio) = self.pending()?.remove(pending_id).ok_or("not_found")?;
        if keep {
            self.save(&sentence, &audio).map(Some)
        } else {
            Ok(None)
        }
    }

    fn save(&self, sentence: &PendingSentence, audio: &[f32]) -> Result<VoiceSample, String> {
        self.store()?
            .add_sample(
                &sentence.text,
                audio,
                sentence.source.clone(),
                sentence.split,
                sentence.sentence_id.as_deref(),
            )
            .map_err(|e| e.to_string())
    }

    pub fn sample_path(&self, sample_id: &str) -> Result<String, String> {
        let store = self.store()?;
        let sample = store
            .samples()
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|s| s.id == sample_id)
            .ok_or("not_found")?;
        Ok(store.wav_path(&sample).to_string_lossy().into_owned())
    }

    /// Deletes a saved sample and its wav, e.g. when the user re-reads a
    /// sentence they got wrong. Errors: `not_found`.
    pub fn discard_sample(&self, sample_id: &str) -> Result<(), String> {
        let store = self.store()?;
        let exists = store
            .samples()
            .map_err(|e| e.to_string())?
            .iter()
            .any(|s| s.id == sample_id);
        if !exists {
            return Err("not_found".to_string());
        }
        store.remove_sample(sample_id).map_err(|e| e.to_string())
    }

    /// Every sample with its wav path, for a training job.
    pub fn samples_with_paths(&self) -> Result<Vec<(VoiceSample, std::path::PathBuf)>, String> {
        let store = self.store()?;
        Ok(store
            .samples()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|s| {
                let path = store.wav_path(&s);
                (s, path)
            })
            .collect())
    }

    /// Stores a correction clip, replacing the earlier one with the same key.
    /// The wav is written before and old wavs deleted after the store lock,
    /// which covers only the profile update. Cleanup of old files is best
    /// effort: once the new sample is stored the call succeeds.
    pub fn replace_correction(
        &self,
        key: &str,
        text: &str,
        audio: &[f32],
    ) -> Result<VoiceSample, String> {
        let sample = VoiceStore::write_sample(
            &self.root,
            text,
            audio,
            SampleSource::Correction,
            Split::Train,
            Some(key),
        )
        .map_err(|e| e.to_string())?;
        let stale = self
            .store()?
            .commit_swap(&sample)
            .map_err(|e| e.to_string())?;
        for path in stale {
            if let Err(e) = std::fs::remove_file(&path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    log::warn!(
                        "Couldn't remove replaced correction {}: {e}",
                        path.display()
                    );
                }
            }
        }
        Ok(sample)
    }

    pub fn mark_trained(&self, ids: &[String]) -> Result<(), String> {
        self.store()?.mark_trained(ids).map_err(|e| e.to_string())
    }

    pub fn counts(&self) -> Result<super::store::SampleCounts, String> {
        self.store()?.counts().map_err(|e| e.to_string())
    }

    /// Sentence ids recorded per pack id (`SampleSource::Pack` samples).
    pub fn recorded_pack_sentences(&self) -> Result<HashMap<String, HashSet<String>>, String> {
        let mut out: HashMap<String, HashSet<String>> = HashMap::new();
        for s in self.store()?.samples().map_err(|e| e.to_string())? {
            if let (SampleSource::Pack { pack_id }, Some(id)) = (s.source, s.sentence_id) {
                out.entry(pack_id).or_default().insert(id);
            }
        }
        Ok(out)
    }

    /// Sentence ids that already have a recording.
    pub fn recorded_sentence_ids(&self) -> Result<HashSet<String>, String> {
        Ok(self
            .store()?
            .samples()
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter_map(|s| s.sentence_id)
            .collect())
    }
}

static PENDING_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_pending_id() -> String {
    format!(
        "pending-{}",
        PENDING_COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct FakeRecorder {
        start_result: Result<(), &'static str>,
        audio: RefCell<Option<Vec<f32>>>,
        silent: bool,
    }

    impl FakeRecorder {
        fn ok(audio: Vec<f32>) -> Self {
            Self {
                start_result: Ok(()),
                audio: RefCell::new(Some(audio)),
                silent: false,
            }
        }
    }

    impl Recorder for FakeRecorder {
        fn start(&self) -> anyhow::Result<()> {
            self.start_result.map_err(|e| anyhow::anyhow!(e))
        }
        fn stop(&self) -> Option<Vec<f32>> {
            self.audio.borrow_mut().take()
        }
        fn last_input_silent(&self) -> bool {
            self.silent
        }
    }

    fn session() -> (tempfile::TempDir, VoiceSession) {
        let dir = tempfile::tempdir().unwrap();
        let store = VoiceStore::open(dir.path().join("voice")).unwrap();
        (dir, VoiceSession::new(store))
    }

    fn sentence() -> PendingSentence {
        PendingSentence {
            sentence_id: Some("g1".into()),
            text: "one two three four five".into(),
            source: SampleSource::General,
            split: Split::Train,
        }
    }

    /// 2 s at 16 kHz: 0.4 s per word for the 5-word sentence.
    fn good_audio() -> Vec<f32> {
        vec![0.1; 32_000]
    }

    #[test]
    fn start_while_dictating_returns_error() {
        let (_d, s) = session();
        let rec = FakeRecorder {
            start_result: Err("Already recording"),
            audio: RefCell::new(None),
            silent: false,
        };
        assert_eq!(s.start(&rec), Err("already_recording".to_string()));
    }

    #[test]
    fn discard_sample_removes_it_and_its_wav() {
        let (_d, s) = session();
        let r = s
            .finish(&FakeRecorder::ok(good_audio()), sentence(), |_| {
                Ok("one two three four five".into())
            })
            .unwrap();
        let id = r.sample.unwrap().id;
        let wav = std::path::PathBuf::from(s.sample_path(&id).unwrap());
        assert!(wav.exists());
        s.discard_sample(&id).unwrap();
        assert!(!wav.exists());
        assert!(s.recorded_sentence_ids().unwrap().is_empty());
        assert_eq!(s.discard_sample(&id), Err("not_found".to_string()));
    }

    #[test]
    fn clear_pending_drops_confirm_clips() {
        let (_d, s) = session();
        let r = s
            .finish(&FakeRecorder::ok(good_audio()), sentence(), |_| {
                Ok("completely different words here".into())
            })
            .unwrap();
        s.clear_pending();
        assert!(s.resolve(&r.pending_id.unwrap(), true).is_err());
    }

    #[test]
    fn poisoned_locks_return_errors_instead_of_panicking() {
        let (_d, s) = session();
        let s = std::sync::Arc::new(s);
        let s2 = s.clone();
        let _ = std::thread::spawn(move || {
            let _a = s2.store.lock().unwrap();
            let _b = s2.pending.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert_eq!(s.resolve("x", true), Err("voice_unavailable".to_string()));
        assert!(s.sample_path("x").is_err());
        assert!(s.recorded_sentence_ids().is_err());
        s.clear_pending();
        let r = s.finish(&FakeRecorder::ok(good_audio()), sentence(), |_| {
            Ok("one two three four five".into())
        });
        assert_eq!(r, Err("voice_unavailable".to_string()));
    }

    #[test]
    fn start_ok_passes_through() {
        let (_d, s) = session();
        assert_eq!(s.start(&FakeRecorder::ok(vec![])), Ok(()));
    }

    #[test]
    fn accepted_clip_is_saved_and_recorded() {
        let (_d, s) = session();
        let rec = FakeRecorder::ok(good_audio());
        let r = s
            .finish(&rec, sentence(), |_| Ok("one two three four five".into()))
            .unwrap();
        assert_eq!(r.verdict, QualityVerdict::Accept);
        let sample = r.sample.expect("saved");
        assert!(r.pending_id.is_none());
        assert!(s.recorded_sentence_ids().unwrap().contains("g1"));
        assert!(std::path::Path::new(&s.sample_path(&sample.id).unwrap()).exists());
    }

    #[test]
    fn rejected_clip_is_dropped() {
        let (_d, s) = session();
        let rec = FakeRecorder::ok(vec![0.0; 32_000]);
        let r = s
            .finish(&rec, sentence(), |_| Ok("one two three four five".into()))
            .unwrap();
        assert!(matches!(r.verdict, QualityVerdict::Reject { .. }));
        assert!(r.sample.is_none() && r.pending_id.is_none());
        assert!(s.recorded_sentence_ids().unwrap().is_empty());
    }

    #[test]
    fn confirm_clip_waits_then_keep_saves() {
        let (_d, s) = session();
        let rec = FakeRecorder::ok(good_audio());
        let r = s
            .finish(&rec, sentence(), |_| {
                Ok("completely different words here".into())
            })
            .unwrap();
        assert!(matches!(r.verdict, QualityVerdict::Confirm { .. }));
        assert!(r.sample.is_none());
        assert!(s.recorded_sentence_ids().unwrap().is_empty());
        let saved = s.resolve(&r.pending_id.unwrap(), true).unwrap();
        assert!(saved.is_some());
        assert!(s.recorded_sentence_ids().unwrap().contains("g1"));
    }

    #[test]
    fn confirm_clip_discard_saves_nothing() {
        let (_d, s) = session();
        let rec = FakeRecorder::ok(good_audio());
        let r = s
            .finish(&rec, sentence(), |_| {
                Ok("completely different words here".into())
            })
            .unwrap();
        let id = r.pending_id.unwrap();
        assert_eq!(s.resolve(&id, false).unwrap(), None);
        assert!(s.resolve(&id, true).is_err());
        assert!(s.recorded_sentence_ids().unwrap().is_empty());
    }

    #[test]
    fn transcription_error_saves_nothing() {
        let (_d, s) = session();
        let rec = FakeRecorder::ok(good_audio());
        let r = s.finish(&rec, sentence(), |_| Err("no_model".into()));
        assert_eq!(r, Err("no_model".to_string()));
        assert!(s.recorded_sentence_ids().unwrap().is_empty());
    }
}
