use serde::{Deserialize, Serialize};
use specta::Type;

use super::wer::wer;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Type)]
#[serde(rename_all = "snake_case")]
pub enum QualityIssue {
    Silent,
    TooLoud,
    TooShort,
    TooLong,
    Mismatch,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Type)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum QualityVerdict {
    Accept,
    Reject { issue: QualityIssue },
    Confirm { issue: QualityIssue },
}

/// About -60 dBFS: below a quiet laptop mic's speech (~0.002), above a
/// room's noise floor. A dead device is caught by `input_silent` instead.
const MIN_RMS: f32 = 0.001;
const CLIP_LEVEL: f32 = 0.99;
const MAX_CLIPPED_SHARE: f32 = 0.001;
const MIN_SECS_PER_WORD: f64 = 0.15;
const MAX_SECS_PER_WORD: f64 = 2.0;
const MAX_WER: f64 = 0.6;

/// Spec §5 quality check, applied in order; the first failing rule wins.
pub fn assess(
    audio: &[f32],
    sample_rate: u32,
    input_silent: bool,
    expected: &str,
    transcript: &str,
) -> QualityVerdict {
    let reject = |issue| QualityVerdict::Reject { issue };

    let rms = if audio.is_empty() {
        0.0
    } else {
        (audio.iter().map(|s| s * s).sum::<f32>() / audio.len() as f32).sqrt()
    };
    if input_silent || rms < MIN_RMS {
        return reject(QualityIssue::Silent);
    }

    let clipped = audio.iter().filter(|s| s.abs() >= CLIP_LEVEL).count();
    if clipped as f32 / audio.len() as f32 > MAX_CLIPPED_SHARE {
        return reject(QualityIssue::TooLoud);
    }

    let words = expected.split_whitespace().count().max(1) as f64;
    let secs_per_word = audio.len() as f64 / f64::from(sample_rate.max(1)) / words;
    if secs_per_word < MIN_SECS_PER_WORD {
        return reject(QualityIssue::TooShort);
    }
    if secs_per_word > MAX_SECS_PER_WORD {
        return reject(QualityIssue::TooLong);
    }

    if wer(expected, transcript) > MAX_WER {
        return QualityVerdict::Confirm {
            issue: QualityIssue::Mismatch,
        };
    }
    QualityVerdict::Accept
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 16_000;
    const FOUR: &str = "the quick brown fox";

    /// `secs` of constant-amplitude audio.
    fn tone(secs: f64, amp: f32) -> Vec<f32> {
        vec![amp; (secs * SR as f64) as usize]
    }

    fn reject(issue: QualityIssue) -> QualityVerdict {
        QualityVerdict::Reject { issue }
    }

    #[test]
    fn silence_is_rejected() {
        let v = assess(&tone(1.6, 0.0), SR, false, FOUR, FOUR);
        assert_eq!(v, reject(QualityIssue::Silent));
    }

    /// A quiet laptop mic delivers speech at RMS ~0.002-0.004; that is speech, not silence.
    #[test]
    fn quiet_microphone_speech_is_accepted() {
        let v = assess(&tone(1.6, 0.0022), SR, false, FOUR, FOUR);
        assert_eq!(v, QualityVerdict::Accept);
    }

    #[test]
    fn near_silent_noise_floor_is_rejected() {
        let v = assess(&tone(1.6, 0.0004), SR, false, FOUR, FOUR);
        assert_eq!(v, reject(QualityIssue::Silent));
    }

    #[test]
    fn input_silent_flag_rejects() {
        let v = assess(&tone(1.6, 0.1), SR, true, FOUR, FOUR);
        assert_eq!(v, reject(QualityIssue::Silent));
    }

    #[test]
    fn clipped_audio_is_rejected() {
        let mut a = tone(1.6, 0.1);
        for s in a.iter_mut().take(100) {
            *s = 1.0;
        }
        let v = assess(&a, SR, false, FOUR, FOUR);
        assert_eq!(v, reject(QualityIssue::TooLoud));
    }

    #[test]
    fn too_fast_is_rejected() {
        let text = "one two three four five six seven eight";
        let v = assess(&tone(1.0, 0.1), SR, false, text, text);
        assert_eq!(v, reject(QualityIssue::TooShort));
    }

    #[test]
    fn too_slow_is_rejected() {
        let text = "one two three four five";
        let v = assess(&tone(11.0, 0.1), SR, false, text, text);
        assert_eq!(v, reject(QualityIssue::TooLong));
    }

    #[test]
    fn high_wer_asks_confirm() {
        let v = assess(&tone(1.6, 0.1), SR, false, FOUR, "the slow green dog");
        assert_eq!(
            v,
            QualityVerdict::Confirm {
                issue: QualityIssue::Mismatch
            }
        );
    }

    #[test]
    fn good_clip_is_accepted() {
        let text = "one two three four five";
        // 2.0 s for 5 words = 0.4 s/word; 1 substitution in 5 = WER 0.2.
        let v = assess(&tone(2.0, 0.1), SR, false, text, "one two three four six");
        assert_eq!(v, QualityVerdict::Accept);
    }

    #[test]
    fn rules_apply_in_order() {
        let v = assess(&tone(1.6, 0.0), SR, false, FOUR, "totally different words");
        assert_eq!(v, reject(QualityIssue::Silent));
    }
}
