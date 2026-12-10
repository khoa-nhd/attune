use super::corpus::{self, CorpusSentence};
use super::history::TrainingRecord;
use super::packs::PackSummary;
use super::store::SampleCounts;
use serde::Serialize;
use specta::Type;
use std::collections::HashSet;

/// Minimum samples before training is offered.
pub const MIN_TRAIN: u32 = 40;
pub const MIN_TEST: u32 = 10;

#[derive(Serialize, Clone, Debug, PartialEq, Type)]
pub struct VoiceOverview {
    pub counts: SampleCounts,
    pub general_done: bool,
    pub can_train: bool,
    pub packs: Vec<PackSummary>,
    pub last_training: Option<TrainingRecord>,
    /// 20+ untrained corrections and the prompt isn't snoozed.
    pub show_correction_prompt: bool,
}

pub fn can_train(counts: &SampleCounts) -> bool {
    counts.train >= MIN_TRAIN && counts.test >= MIN_TEST
}

/// The correction prompt only helps when training can actually start.
pub fn show_correction_prompt(counts: &SampleCounts, snoozed_until: Option<i64>, now: i64) -> bool {
    can_train(counts)
        && super::corrections::should_prompt(counts.untrained_corrections, snoozed_until, now)
}

pub fn build_overview(
    counts: SampleCounts,
    corpus: &[CorpusSentence],
    recorded_ids: &HashSet<String>,
    packs: Vec<PackSummary>,
    last_training: Option<TrainingRecord>,
    show_correction_prompt: bool,
) -> VoiceOverview {
    VoiceOverview {
        can_train: can_train(&counts),
        counts,
        general_done: corpus::general_done(corpus, recorded_ids),
        packs,
        last_training,
        show_correction_prompt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(train: u32, test: u32) -> SampleCounts {
        SampleCounts {
            train,
            test,
            untrained_corrections: 0,
        }
    }

    #[test]
    fn can_train_thresholds() {
        assert!(can_train(&counts(40, 10)));
        assert!(!can_train(&counts(39, 10)));
        assert!(!can_train(&counts(40, 9)));
        assert!(!can_train(&counts(0, 0)));
    }

    #[test]
    fn correction_prompt_needs_trainable_profile() {
        let mut c = counts(39, 10);
        c.untrained_corrections = 25;
        assert!(!show_correction_prompt(&c, None, 100));
        c.train = 40;
        assert!(show_correction_prompt(&c, None, 100));
        assert!(!show_correction_prompt(&c, Some(200), 100));
    }

    #[test]
    fn overview_for_empty_profile() {
        let o = build_overview(counts(0, 0), &[], &HashSet::new(), vec![], None, false);
        assert!(!o.general_done && !o.can_train);
        assert!(o.packs.is_empty() && o.last_training.is_none());
    }

    #[test]
    fn overview_after_first_session() {
        let corpus: Vec<CorpusSentence> = (0..60)
            .map(|i| CorpusSentence {
                id: format!("s{i:02}"),
                text: "x".into(),
                tags: vec![],
                test: i < 12,
            })
            .collect();
        let recorded: HashSet<String> = corpus.iter().map(|s| s.id.clone()).collect();
        assert!(corpus::general_done(&corpus, &recorded));
        let o = build_overview(counts(48, 12), &corpus, &recorded, vec![], None, false);
        assert!(o.general_done && o.can_train);
        let partial: HashSet<String> = corpus.iter().take(20).map(|s| s.id.clone()).collect();
        let o = build_overview(counts(8, 12), &corpus, &partial, vec![], None, false);
        assert!(!o.general_done && !o.can_train);
    }
}
