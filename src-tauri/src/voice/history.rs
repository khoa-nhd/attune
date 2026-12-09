//! Training history: `voice/models.json`, one record per finished job.

use serde::{Deserialize, Serialize};
use specta::Type;
use std::path::Path;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct TrainingRecord {
    /// 1 for the first finished job, then counting up.
    pub version: u32,
    /// The installed model's id; `None` when the old model was kept.
    pub model_id: Option<String>,
    pub base_model: String,
    pub accuracy_before: f32,
    pub accuracy_base: f32,
    pub accuracy_after: f32,
    pub accepted: bool,
    pub created_at: i64,
}

fn history_path(voice_dir: &Path) -> std::path::PathBuf {
    voice_dir.join("models.json")
}

/// Every record, oldest first. A missing file is an empty history.
pub fn load(voice_dir: &Path) -> anyhow::Result<Vec<TrainingRecord>> {
    let path = history_path(voice_dir);
    if !path.exists() {
        return Ok(Vec::new());
    }
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

pub fn last(voice_dir: &Path) -> anyhow::Result<Option<TrainingRecord>> {
    Ok(load(voice_dir)?.pop())
}

/// Appends a record, giving it the next version. Returns the stored record.
pub fn append(voice_dir: &Path, mut record: TrainingRecord) -> anyhow::Result<TrainingRecord> {
    let mut all = load(voice_dir)?;
    record.version = all.last().map_or(1, |r| r.version + 1);
    all.push(record.clone());
    let tmp = voice_dir.join("models.json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&all)?)?;
    std::fs::rename(&tmp, history_path(voice_dir))?;
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(accepted: bool) -> TrainingRecord {
        TrainingRecord {
            version: 0,
            model_id: accepted.then(|| "attune-voice-v1".to_string()),
            base_model: "openai/whisper-small.en".into(),
            accuracy_before: 82.0,
            accuracy_base: 80.0,
            accuracy_after: 95.0,
            accepted,
            created_at: 1,
        }
    }

    #[test]
    fn missing_history_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(dir.path()).unwrap().is_empty());
        assert_eq!(last(dir.path()).unwrap(), None);
    }

    #[test]
    fn append_numbers_versions_and_last_returns_newest() {
        let dir = tempfile::tempdir().unwrap();
        let a = append(dir.path(), record(true)).unwrap();
        let b = append(dir.path(), record(false)).unwrap();
        assert_eq!((a.version, b.version), (1, 2));
        assert_eq!(load(dir.path()).unwrap(), vec![a, b.clone()]);
        assert_eq!(last(dir.path()).unwrap(), Some(b));
    }
}
