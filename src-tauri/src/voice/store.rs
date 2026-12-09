use crate::audio_toolkit::audio::save_wav_file;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SampleSource {
    General,
    Pack { pack_id: String },
    Correction,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Type)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Test,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct VoiceSample {
    pub id: String,
    pub sentence_id: Option<String>,
    pub text: String,
    pub wav_file: String,
    pub source: SampleSource,
    pub split: Split,
    pub recorded_at: i64,
    pub trained: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct SampleCounts {
    pub train: u32,
    pub test: u32,
    pub untrained_corrections: u32,
}

pub struct VoiceStore {
    root: PathBuf,
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{:x}{:x}{:04x}", nanos, std::process::id(), n & 0xffff)
}

impl VoiceStore {
    /// Writes a new sample's wav under `root` without touching the profile,
    /// so it can happen outside the store lock. Pair with `commit_swap`.
    pub fn write_sample(
        root: &std::path::Path,
        text: &str,
        audio: &[f32],
        source: SampleSource,
        split: Split,
        sentence_id: Option<&str>,
    ) -> Result<VoiceSample> {
        let id = new_id();
        let sample = VoiceSample {
            wav_file: format!("recordings/{id}.wav"),
            id,
            sentence_id: sentence_id.map(str::to_string),
            text: text.to_string(),
            source,
            split,
            recorded_at: chrono::Utc::now().timestamp(),
            trained: false,
        };
        save_wav_file(root.join(&sample.wav_file), audio)?;
        Ok(sample)
    }

    /// Adds an already-written sample and drops every Correction sample with
    /// the same `sentence_id`, in one read-modify-write of the profile.
    /// Returns the dropped samples' wav paths; the caller deletes them after
    /// releasing the store lock. If the profile can't be saved the new wav is
    /// removed and nothing changes.
    pub fn commit_swap(&self, new: &VoiceSample) -> Result<Vec<PathBuf>> {
        let mut all = self.samples()?;
        let mut stale = Vec::new();
        all.retain(|s| {
            let same = s.source == SampleSource::Correction
                && s.sentence_id.is_some()
                && s.sentence_id == new.sentence_id;
            if same {
                stale.push(self.wav_path(s));
            }
            !same
        });
        all.push(new.clone());
        if let Err(e) = self.save(&all) {
            let _ = std::fs::remove_file(self.wav_path(new));
            return Err(e);
        }
        Ok(stale)
    }

    pub fn open(root: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(root.join("recordings"))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    fn profile_path(&self) -> PathBuf {
        self.root.join("profile.json")
    }

    pub fn samples(&self) -> Result<Vec<VoiceSample>> {
        let path = self.profile_path();
        if !path.exists() {
            return Ok(Vec::new());
        }
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    fn save(&self, samples: &[VoiceSample]) -> Result<()> {
        let tmp = self.root.join("profile.json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(samples)?)?;
        std::fs::rename(&tmp, self.profile_path())?;
        Ok(())
    }

    pub fn add_sample(
        &self,
        text: &str,
        audio: &[f32],
        source: SampleSource,
        split: Split,
        sentence_id: Option<&str>,
    ) -> Result<VoiceSample> {
        let id = new_id();
        let sample = VoiceSample {
            wav_file: format!("recordings/{id}.wav"),
            id,
            sentence_id: sentence_id.map(str::to_string),
            text: text.to_string(),
            source,
            split,
            recorded_at: chrono::Utc::now().timestamp(),
            trained: false,
        };
        save_wav_file(self.wav_path(&sample), audio)?;
        let mut all = self.samples()?;
        all.push(sample.clone());
        self.save(&all)?;
        Ok(sample)
    }

    #[allow(dead_code)] // Used by later tasks.
    pub fn remove_sample(&self, id: &str) -> Result<()> {
        let mut all = self.samples()?;
        let pos = all
            .iter()
            .position(|s| s.id == id)
            .ok_or_else(|| anyhow!("sample not found: {id}"))?;
        let sample = all.remove(pos);
        self.save(&all)?;
        let wav = self.wav_path(&sample);
        if wav.exists() {
            std::fs::remove_file(wav)?;
        }
        Ok(())
    }

    pub fn mark_trained(&self, ids: &[String]) -> Result<()> {
        let mut all = self.samples()?;
        for s in all.iter_mut().filter(|s| ids.contains(&s.id)) {
            s.trained = true;
        }
        self.save(&all)
    }

    pub fn wav_path(&self, sample: &VoiceSample) -> PathBuf {
        self.root.join(&sample.wav_file)
    }

    pub fn counts(&self) -> Result<SampleCounts> {
        let mut c = SampleCounts {
            train: 0,
            test: 0,
            untrained_corrections: 0,
        };
        for s in self.samples()? {
            match s.split {
                Split::Train => c.train += 1,
                Split::Test => c.test += 1,
            }
            if s.source == SampleSource::Correction && !s.trained {
                c.untrained_corrections += 1;
            }
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, VoiceStore) {
        let dir = tempfile::tempdir().unwrap();
        let s = VoiceStore::open(dir.path().join("voice")).unwrap();
        (dir, s)
    }

    fn audio() -> Vec<f32> {
        vec![0.1; 1600]
    }

    #[test]
    fn missing_profile_is_empty() {
        let (_d, s) = store();
        assert!(s.samples().unwrap().is_empty());
    }

    #[test]
    fn add_then_list_roundtrip() {
        let (_d, s) = store();
        let a = s
            .add_sample(
                "hello",
                &audio(),
                SampleSource::General,
                Split::Train,
                Some("s1"),
            )
            .unwrap();
        let list = s.samples().unwrap();
        assert_eq!(list, vec![a.clone()]);
        assert_eq!(a.sentence_id.as_deref(), Some("s1"));
        assert!(!a.trained);
        assert!(s.wav_path(&a).exists());
    }

    #[test]
    fn remove_deletes_wav_and_entry() {
        let (_d, s) = store();
        let a = s
            .add_sample("hi", &audio(), SampleSource::General, Split::Train, None)
            .unwrap();
        let b = s
            .add_sample("yo", &audio(), SampleSource::General, Split::Test, None)
            .unwrap();
        assert_ne!(a.id, b.id);
        s.remove_sample(&a.id).unwrap();
        assert!(!s.wav_path(&a).exists());
        assert_eq!(s.samples().unwrap(), vec![b]);
    }

    #[test]
    fn mark_trained_sets_flag() {
        let (_d, s) = store();
        let a = s
            .add_sample("hi", &audio(), SampleSource::General, Split::Train, None)
            .unwrap();
        let b = s
            .add_sample("yo", &audio(), SampleSource::General, Split::Train, None)
            .unwrap();
        s.mark_trained(&[a.id.clone()]).unwrap();
        let list = s.samples().unwrap();
        assert!(list.iter().find(|x| x.id == a.id).unwrap().trained);
        assert!(!list.iter().find(|x| x.id == b.id).unwrap().trained);
    }

    #[test]
    fn counts_split_and_corrections() {
        let (_d, s) = store();
        s.add_sample("a", &audio(), SampleSource::General, Split::Train, None)
            .unwrap();
        s.add_sample(
            "b",
            &audio(),
            SampleSource::Pack {
                pack_id: "p".into(),
            },
            Split::Test,
            None,
        )
        .unwrap();
        let c1 = s
            .add_sample("c", &audio(), SampleSource::Correction, Split::Train, None)
            .unwrap();
        s.add_sample("d", &audio(), SampleSource::Correction, Split::Train, None)
            .unwrap();
        s.mark_trained(&[c1.id]).unwrap();
        let c = s.counts().unwrap();
        assert_eq!((c.train, c.test, c.untrained_corrections), (3, 1, 1));
    }
}
