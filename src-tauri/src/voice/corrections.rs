use std::path::Path;

use super::quality::{assess, QualityIssue, QualityVerdict};
use super::session::{VoiceSession, SAMPLE_RATE};
use super::store::VoiceSample;
use crate::audio_toolkit::audio::{decode_audio_file, read_wav_samples};

/// Untrained corrections needed before the app offers to train again.
pub const CORRECTION_PROMPT_THRESHOLD: u32 = 20;
/// How long "Later" hides the prompt.
pub const SNOOZE_SECS: i64 = 7 * 24 * 3600;
/// Longest corrected text accepted, in characters.
pub const MAX_TEXT_CHARS: usize = 500;

pub fn should_prompt(untrained_corrections: u32, snoozed_until: Option<i64>, now: i64) -> bool {
    untrained_corrections >= CORRECTION_PROMPT_THRESHOLD
        && snoozed_until.is_none_or(|until| now >= until)
}

/// Key under which a history entry's correction is stored, so correcting
/// the same entry again replaces it.
fn sample_key(history_id: i64) -> String {
    format!("history:{history_id}")
}

/// History recordings are written as 16 kHz mono; anything else is decoded
/// (downmixed and resampled) with the file-import path.
fn load_audio(wav_path: &Path) -> Result<Vec<f32>, String> {
    match wav_path.try_exists() {
        Ok(true) => {}
        Ok(false) => return Err("audio_missing".to_string()),
        Err(_) => return Err("audio_unreadable".to_string()),
    }
    let native = hound::WavReader::open(wav_path)
        .map(|r| r.spec().channels == 1 && r.spec().sample_rate == SAMPLE_RATE)
        .unwrap_or(false);
    let audio = if native {
        read_wav_samples(wav_path)
    } else {
        decode_audio_file(wav_path)
    };
    audio.map_err(|e| {
        log::warn!("Failed to read history audio {}: {e:?}", wav_path.display());
        "audio_unreadable".to_string()
    })
}

/// Turns a history recording plus the user's corrected text into a training
/// sample. Errors: `bad_text`, `audio_missing`, `audio_unreadable`, `silent`, `too_loud`.
/// Length and WER are not checked: the correction explains any mismatch.
pub fn save(
    session: &VoiceSession,
    history_id: i64,
    wav_path: &Path,
    corrected_text: &str,
) -> Result<VoiceSample, String> {
    let text = corrected_text.trim();
    if text.is_empty() || text.chars().count() > MAX_TEXT_CHARS {
        return Err("bad_text".to_string());
    }
    let audio = load_audio(wav_path)?;
    if audio.is_empty() {
        return Err("audio_unreadable".to_string());
    }
    match assess(&audio, SAMPLE_RATE, false, text, text) {
        QualityVerdict::Reject {
            issue: QualityIssue::Silent,
        } => return Err("silent".to_string()),
        QualityVerdict::Reject {
            issue: QualityIssue::TooLoud,
        } => return Err("too_loud".to_string()),
        _ => {}
    }
    session.replace_correction(&sample_key(history_id), text, &audio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_toolkit::audio::save_wav_file;
    use crate::voice::store::{SampleSource, Split, VoiceStore};

    #[test]
    fn prompt_at_threshold() {
        assert!(should_prompt(CORRECTION_PROMPT_THRESHOLD, None, 1_000));
        assert!(should_prompt(CORRECTION_PROMPT_THRESHOLD + 5, None, 1_000));
    }

    #[test]
    fn no_prompt_below_threshold() {
        assert!(!should_prompt(CORRECTION_PROMPT_THRESHOLD - 1, None, 1_000));
        assert!(!should_prompt(0, None, 1_000));
    }

    #[test]
    fn snooze_suppresses_until_time() {
        let n = CORRECTION_PROMPT_THRESHOLD;
        assert!(!should_prompt(n, Some(2_000), 1_999));
        assert!(should_prompt(n, Some(2_000), 2_000));
        assert!(should_prompt(n, Some(2_000), 2_001));
    }

    fn session() -> (tempfile::TempDir, VoiceSession) {
        let dir = tempfile::tempdir().unwrap();
        let store = VoiceStore::open(dir.path().join("voice")).unwrap();
        (dir, VoiceSession::new(store))
    }

    fn history_wav(dir: &Path, name: &str, amp: f32) -> std::path::PathBuf {
        let path = dir.join(name);
        save_wav_file(&path, &vec![amp; 16_000]).unwrap();
        path
    }

    #[test]
    fn correction_copies_audio_into_voice_store() {
        let (dir, session) = session();
        let wav = history_wav(dir.path(), "h1.wav", 0.1);
        let sample = save(&session, 7, &wav, "  the corrected words ").unwrap();
        assert_eq!(sample.text, "the corrected words");
        assert_eq!(sample.source, SampleSource::Correction);
        assert_eq!(sample.split, Split::Train);
        assert!(!sample.trained);
        let stored = session.sample_path(&sample.id).unwrap();
        assert!(Path::new(&stored).exists());
        assert_ne!(Path::new(&stored), wav.as_path());
        assert_eq!(session.counts().unwrap().untrained_corrections, 1);
    }

    #[test]
    fn saving_same_history_id_replaces() {
        let (dir, session) = session();
        let wav = history_wav(dir.path(), "h1.wav", 0.1);
        let first = save(&session, 7, &wav, "first").unwrap();
        let second = save(&session, 7, &wav, "second").unwrap();
        assert_ne!(first.id, second.id);
        let all = session.samples_with_paths().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].0.text, "second");
        assert!(all[0].1.exists());
        assert_ne!(all[0].0.id, first.id);
        let old = all[0].1.with_file_name(format!("{}.wav", first.id));
        assert!(!old.exists(), "old wav must be removed");
        save(&session, 8, &wav, "other").unwrap();
        assert_eq!(session.counts().unwrap().untrained_corrections, 2);
    }

    #[test]
    fn missing_audio_is_error() {
        let (dir, session) = session();
        let r = save(&session, 1, &dir.path().join("gone.wav"), "hello");
        assert_eq!(r.unwrap_err(), "audio_missing");
    }

    #[test]
    fn bad_text_is_error() {
        let (dir, session) = session();
        let wav = history_wav(dir.path(), "h1.wav", 0.1);
        assert_eq!(save(&session, 1, &wav, "   ").unwrap_err(), "bad_text");
        let long = "a".repeat(MAX_TEXT_CHARS + 1);
        assert_eq!(save(&session, 1, &wav, &long).unwrap_err(), "bad_text");
        assert!(save(&session, 1, &wav, &"a".repeat(MAX_TEXT_CHARS)).is_ok());
    }

    #[test]
    fn silent_and_loud_audio_rejected() {
        let (dir, session) = session();
        let quiet = history_wav(dir.path(), "q.wav", 0.0);
        assert_eq!(save(&session, 1, &quiet, "hi").unwrap_err(), "silent");
        let loud = history_wav(dir.path(), "l.wav", 1.0);
        assert_eq!(save(&session, 1, &loud, "hi").unwrap_err(), "too_loud");
        assert_eq!(session.counts().unwrap().untrained_corrections, 0);
    }

    #[test]
    fn length_mismatch_is_not_rejected() {
        let (dir, session) = session();
        // 1 s of audio for a 12-word text would be "too short" for a reading.
        let wav = history_wav(dir.path(), "h.wav", 0.1);
        let text = "one two three four five six seven eight nine ten eleven twelve";
        assert!(save(&session, 1, &wav, text).is_ok());
    }

    #[test]
    fn trained_then_replaced_counts_again() {
        let (dir, session) = session();
        let wav = history_wav(dir.path(), "h1.wav", 0.1);
        let first = save(&session, 7, &wav, "first").unwrap();
        session.mark_trained(&[first.id.clone()]).unwrap();
        assert_eq!(session.counts().unwrap().untrained_corrections, 0);
        let second = save(&session, 7, &wav, "second").unwrap();
        let all = session.samples_with_paths().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].0.id, second.id);
        assert!(!all[0].0.trained);
        assert_eq!(session.counts().unwrap().untrained_corrections, 1);
    }

    #[test]
    fn old_wav_gone_or_undeletable_still_ok() {
        let (dir, session) = session();
        let wav = history_wav(dir.path(), "h1.wav", 0.1);
        let first = save(&session, 7, &wav, "first").unwrap();
        let old = std::path::PathBuf::from(session.sample_path(&first.id).unwrap());
        // Undeletable: a non-empty directory sits where the file was.
        std::fs::remove_file(&old).unwrap();
        std::fs::create_dir(&old).unwrap();
        std::fs::write(old.join("keep"), b"x").unwrap();
        let second = save(&session, 7, &wav, "second").unwrap();
        let all = session.samples_with_paths().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].0.id, second.id);
        // Already gone.
        let gone = std::path::PathBuf::from(session.sample_path(&second.id).unwrap());
        std::fs::remove_file(&gone).unwrap();
        let third = save(&session, 7, &wav, "third").unwrap();
        let all = session.samples_with_paths().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].0.id, third.id);
    }

    #[test]
    fn unreadable_audio_is_not_missing() {
        let (dir, session) = session();
        let bad = dir.path().join("bad.wav");
        std::fs::write(&bad, b"not a wav file").unwrap();
        assert_eq!(
            save(&session, 1, &bad, "hi").unwrap_err(),
            "audio_unreadable"
        );
    }
}
