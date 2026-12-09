use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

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
    store: Mutex<VoiceStore>,
    pending: Mutex<HashMap<String, (PendingSentence, Vec<f32>)>>,
}

impl VoiceSession {
    pub fn new(store: VoiceStore) -> Self {
        Self {
            store: Mutex::new(store),
            pending: Mutex::new(HashMap::new()),
        }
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
                self.pending
                    .lock()
                    .unwrap()
                    .insert(id.clone(), (sentence, audio));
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
    pub fn resolve(&self, pending_id: &str, keep: bool) -> Result<Option<VoiceSample>, String> {
        let (sentence, audio) = self
            .pending
            .lock()
            .unwrap()
            .remove(pending_id)
            .ok_or("not_found")?;
        if keep {
            self.save(&sentence, &audio).map(Some)
        } else {
            Ok(None)
        }
    }

    fn save(&self, sentence: &PendingSentence, audio: &[f32]) -> Result<VoiceSample, String> {
        self.store
            .lock()
            .unwrap()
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
        let store = self.store.lock().unwrap();
        let sample = store
            .samples()
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|s| s.id == sample_id)
            .ok_or("not_found")?;
        Ok(store.wav_path(&sample).to_string_lossy().into_owned())
    }

    /// Sentence ids that already have a recording.
    pub fn recorded_sentence_ids(&self) -> Result<HashSet<String>, String> {
        Ok(self
            .store
            .lock()
            .unwrap()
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
