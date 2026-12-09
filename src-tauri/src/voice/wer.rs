/// Normalize text for WER: lowercase, hyphens to spaces, drop everything that
/// is not alphanumeric, `'` or whitespace, collapse whitespace, trim.
pub fn normalize(text: &str) -> String {
    let cleaned: String = text
        .to_lowercase()
        .chars()
        .map(|c| if c == '-' { ' ' } else { c })
        .filter(|c| c.is_alphanumeric() || *c == '\'' || c.is_whitespace())
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn edits_and_len(reference: &str, hypothesis: &str) -> (usize, usize) {
    let r = normalize(reference);
    let h = normalize(hypothesis);
    let r: Vec<&str> = r.split_whitespace().collect();
    let h: Vec<&str> = h.split_whitespace().collect();
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for i in 1..=r.len() {
        let mut cur = vec![i; h.len() + 1];
        for j in 1..=h.len() {
            let sub = prev[j - 1] + usize::from(r[i - 1] != h[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        prev = cur;
    }
    (prev[h.len()], r.len())
}

/// Word-level Levenshtein distance divided by the reference word count.
pub fn wer(reference: &str, hypothesis: &str) -> f64 {
    let (edits, len) = edits_and_len(reference, hypothesis);
    if len == 0 {
        return if edits == 0 { 0.0 } else { 1.0 };
    }
    edits as f64 / len as f64
}

/// Sum of edits over sum of reference words across all pairs.
#[allow(dead_code)] // Used by later tasks.
pub fn corpus_wer(pairs: &[(String, String)]) -> f64 {
    let (mut edits, mut len) = (0usize, 0usize);
    for (r, h) in pairs {
        let (e, l) = edits_and_len(r, h);
        edits += e;
        len += l;
    }
    if len == 0 {
        return if edits == 0 { 0.0 } else { 1.0 };
    }
    edits as f64 / len as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize)]
    struct Case {
        input: String,
        expected: String,
    }

    #[test]
    fn normalize_matches_shared_cases() {
        let cases: Vec<Case> = serde_json::from_str(include_str!(
            "../../resources/training/normalize_cases.json"
        ))
        .unwrap();
        assert!(cases.len() >= 5);
        for c in cases {
            assert_eq!(normalize(&c.input), c.expected, "input: {:?}", c.input);
        }
    }

    #[test]
    fn wer_identical_is_zero() {
        assert_eq!(wer("hello world", "Hello, world!"), 0.0);
    }

    #[test]
    fn wer_one_substitution_of_four_is_quarter() {
        assert_eq!(wer("a b c d", "a x c d"), 0.25);
    }

    #[test]
    fn wer_empty_reference_nonempty_hyp_is_one() {
        assert_eq!(wer("", "something"), 1.0);
    }

    #[test]
    fn wer_both_empty_is_zero() {
        assert_eq!(wer("", ""), 0.0);
    }

    #[test]
    fn corpus_wer_weights_by_reference_length() {
        let pairs = vec![
            ("a b".to_string(), "a b".to_string()),
            ("c d e f".to_string(), "x y e f".to_string()),
        ];
        assert_eq!(corpus_wer(&pairs), 2.0 / 6.0);
    }
}
