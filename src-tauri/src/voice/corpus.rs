use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::HashSet;
use std::sync::OnceLock;

pub const FIRST_SESSION_TRAIN: usize = 48;
pub const NEXT_SESSION_SIZE: usize = 30;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct CorpusSentence {
    pub id: String,
    pub text: String,
    pub tags: Vec<String>,
    pub test: bool,
}

#[derive(Deserialize)]
struct CorpusFile {
    #[allow(dead_code)]
    schema: u32,
    sentences: Vec<CorpusSentence>,
}

const GENERAL_JSON: &str = include_str!("../../resources/training/general_en.json");
static GENERAL: OnceLock<Vec<CorpusSentence>> = OnceLock::new();

/// The bundled general corpus, embedded in the binary and parsed once.
pub fn general() -> Result<&'static [CorpusSentence]> {
    if let Some(c) = GENERAL.get() {
        return Ok(c);
    }
    let parsed = parse_corpus(GENERAL_JSON)?;
    Ok(GENERAL.get_or_init(|| parsed))
}

fn parse_corpus(raw: &str) -> Result<Vec<CorpusSentence>> {
    let file: CorpusFile = serde_json::from_str(raw).context("parsing corpus json")?;
    Ok(file.sentences)
}

/// Greedy pick of up to `n` sentences, each adding the most uncovered tags.
fn pick_train(pool: &[&CorpusSentence], n: usize) -> Vec<CorpusSentence> {
    let mut remaining: Vec<&CorpusSentence> = pool.to_vec();
    remaining.sort_by(|a, b| a.id.cmp(&b.id));
    let all_tags: HashSet<&str> = remaining
        .iter()
        .flat_map(|s| s.tags.iter().map(String::as_str))
        .collect();
    let mut covered: HashSet<&str> = HashSet::new();
    let mut out = Vec::new();
    while out.len() < n && !remaining.is_empty() {
        if !all_tags.is_empty() && all_tags.iter().all(|t| covered.contains(t)) {
            covered.clear();
        }
        // First maximum wins, and `remaining` is sorted by id, so ties go to the lowest id.
        let mut best = 0;
        let mut best_gain = 0;
        for (i, s) in remaining.iter().enumerate() {
            let gain = s
                .tags
                .iter()
                .filter(|t| !covered.contains(t.as_str()))
                .count();
            if i == 0 || gain > best_gain {
                best = i;
                best_gain = gain;
            }
        }
        let pick = remaining.remove(best);
        covered.extend(pick.tags.iter().map(String::as_str));
        out.push(pick.clone());
    }
    out
}

/// True once the first session is complete: every test sentence and at least
/// `FIRST_SESSION_TRAIN` train sentences are recorded.
pub fn general_done(corpus: &[CorpusSentence], recorded_ids: &HashSet<String>) -> bool {
    let tests_done = corpus
        .iter()
        .filter(|s| s.test)
        .all(|s| recorded_ids.contains(&s.id));
    let recorded_train = corpus
        .iter()
        .filter(|s| !s.test && recorded_ids.contains(&s.id))
        .count();
    tests_done && recorded_train >= FIRST_SESSION_TRAIN
}

pub fn next_batch(
    corpus: &[CorpusSentence],
    recorded_ids: &HashSet<String>,
) -> Vec<CorpusSentence> {
    let recorded_train = corpus
        .iter()
        .filter(|s| !s.test && recorded_ids.contains(&s.id))
        .count();
    let train: Vec<&CorpusSentence> = corpus
        .iter()
        .filter(|s| !s.test && !recorded_ids.contains(&s.id))
        .collect();
    if !general_done(corpus, recorded_ids) {
        // First session, possibly interrupted: offer every unrecorded test sentence.
        let mut batch: Vec<CorpusSentence> = corpus
            .iter()
            .filter(|s| s.test && !recorded_ids.contains(&s.id))
            .cloned()
            .collect();
        batch.sort_by(|a, b| a.id.cmp(&b.id));
        batch.extend(pick_train(
            &train,
            FIRST_SESSION_TRAIN.saturating_sub(recorded_train),
        ));
        batch
    } else {
        pick_train(&train, NEXT_SESSION_SIZE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAGS: [&str; 14] = [
        "th",
        "r_l",
        "v_w",
        "final_consonant",
        "consonant_cluster",
        "short_long_vowel",
        "schwa",
        "word_stress",
        "s_z",
        "sh_ch",
        "j_y",
        "ed_ending",
        "plural_s",
        "linking",
    ];

    fn real() -> Vec<CorpusSentence> {
        general().unwrap().to_vec()
    }

    #[test]
    fn embedded_general_corpus_loads_once() {
        let a = general().unwrap();
        assert_eq!(a.len(), 120);
        assert!(std::ptr::eq(a, general().unwrap()));
    }

    fn sent(id: &str, tags: &[&str], test: bool) -> CorpusSentence {
        CorpusSentence {
            id: id.into(),
            text: format!("sentence {id}"),
            tags: tags.iter().map(|t| t.to_string()).collect(),
            test,
        }
    }

    fn small() -> Vec<CorpusSentence> {
        let mut v = Vec::new();
        for i in 0..14 {
            v.push(sent(&format!("t{i:02}"), &["th"], true));
        }
        for i in 0..100 {
            let tag = TAGS[i % 14];
            v.push(sent(&format!("s{i:03}"), &[tag], false));
        }
        v
    }

    #[test]
    fn corpus_file_is_valid() {
        let c = real();
        assert_eq!(c.len(), 120);
        assert_eq!(c.iter().filter(|s| s.test).count(), 12);
        let ids: HashSet<_> = c.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids.len(), 120);
        for s in &c {
            let w = s.text.split_whitespace().count();
            assert!((6..=20).contains(&w), "{} has {w} words", s.id);
            assert!(s.tags.iter().all(|t| TAGS.contains(&t.as_str())));
        }
        for tag in TAGS {
            let n = c.iter().filter(|s| s.tags.iter().any(|t| t == tag)).count();
            assert!(n >= 8, "tag {tag} only in {n} sentences");
            assert!(
                c.iter().any(|s| s.test && s.tags.iter().any(|t| t == tag)),
                "test set misses {tag}"
            );
        }
    }

    #[test]
    fn first_batch_is_12_test_plus_48_train() {
        let c = real();
        let b = next_batch(&c, &HashSet::new());
        assert_eq!(b.len(), 60);
        assert_eq!(b.iter().filter(|s| s.test).count(), 12);
        assert_eq!(b.iter().filter(|s| !s.test).count(), FIRST_SESSION_TRAIN);
        let ids: HashSet<_> = b.iter().map(|s| &s.id).collect();
        assert_eq!(ids.len(), 60);
    }

    #[test]
    fn next_batch_skips_recorded() {
        let c = real();
        let first = next_batch(&c, &HashSet::new());
        let recorded: HashSet<String> = first.iter().map(|s| s.id.clone()).collect();
        let b = next_batch(&c, &recorded);
        assert_eq!(b.len(), NEXT_SESSION_SIZE);
        assert!(b.iter().all(|s| !s.test && !recorded.contains(&s.id)));
    }

    #[test]
    fn next_batch_is_deterministic() {
        let c = small();
        let r: HashSet<String> = ["s000".to_string()].into();
        assert_eq!(next_batch(&c, &r), next_batch(&c, &r));
        let first = next_batch(&c, &HashSet::new());
        assert_eq!(first, next_batch(&c, &HashSet::new()));
    }

    #[test]
    fn greedy_prefers_new_tags_then_resets() {
        let c = vec![
            sent("a", &["th"], false),
            sent("b", &["th", "r_l"], false),
            sent("c", &["r_l"], false),
            sent("d", &["th"], false),
        ];
        let r: HashSet<String> = ["zz".to_string()].into();
        let ids: Vec<_> = next_batch(&c, &r).into_iter().map(|s| s.id).collect();
        // b covers both tags; then the set resets and ties go to lowest id.
        assert_eq!(ids, vec!["b", "a", "c", "d"]);
    }

    #[test]
    fn interrupted_first_session_resumes_with_remaining_test_sentences() {
        let c = real();
        let first = next_batch(&c, &HashSet::new());
        let recorded: HashSet<String> = first
            .iter()
            .filter(|s| s.test)
            .take(5)
            .chain(first.iter().filter(|s| !s.test).take(15))
            .map(|s| s.id.clone())
            .collect();
        assert_eq!(recorded.len(), 20);
        let b = next_batch(&c, &recorded);
        assert_eq!(b.iter().filter(|s| s.test).count(), 7);
        assert_eq!(b.iter().filter(|s| !s.test).count(), 33);
        assert!(b.iter().all(|s| !recorded.contains(&s.id)));
    }

    #[test]
    fn exhausted_corpus_returns_empty() {
        let c = real();
        let all: HashSet<String> = c.iter().map(|s| s.id.clone()).collect();
        assert!(next_batch(&c, &all).is_empty());
    }

    #[test]
    fn general_done_needs_all_tests_and_48_train() {
        let c = real();
        assert!(!general_done(&c, &HashSet::new()));
        let first = next_batch(&c, &HashSet::new());
        let all: HashSet<String> = first.iter().map(|s| s.id.clone()).collect();
        assert!(general_done(&c, &all));
        // One test sentence missing.
        let mut missing_test = all.clone();
        let t = first.iter().find(|s| s.test).unwrap();
        missing_test.remove(&t.id);
        assert!(!general_done(&c, &missing_test));
        // One train sentence short.
        let mut short_train = all.clone();
        let tr = first.iter().find(|s| !s.test).unwrap();
        short_train.remove(&tr.id);
        assert!(!general_done(&c, &short_train));
    }

    #[test]
    fn general_done_agrees_with_next_batch_mode() {
        let c = real();
        let first = next_batch(&c, &HashSet::new());
        let all: HashSet<String> = first.iter().map(|s| s.id.clone()).collect();
        assert_eq!(next_batch(&c, &all).len(), NEXT_SESSION_SIZE);
        assert!(general_done(&c, &all));
    }
}
