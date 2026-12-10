//! Domain packs: vocabulary plus practice sentences for one field of work.

use super::session::PendingSentence;
use super::store::{SampleSource, Split};
use crate::settings::get_settings;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const MAX_PACK_BYTES: u64 = 512 * 1024;
pub const PACK_SCHEMA: u32 = 1;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct PackSentence {
    pub id: String,
    pub text: String,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Type)]
#[serde(rename_all = "snake_case")]
pub enum PackSource {
    Preset,
    Generated,
    Library,
    Imported,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct Pack {
    pub schema: u32,
    pub id: String,
    pub title: String,
    pub description: String,
    pub language: String,
    pub terms: Vec<String>,
    pub sentences: Vec<PackSentence>,
    pub source: PackSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
}

#[derive(Serialize, Clone, Debug, PartialEq, Type)]
pub struct PackSummary {
    pub id: String,
    pub title: String,
    pub source: PackSource,
    pub enabled: bool,
    pub recorded: u32,
    pub total: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PackError {
    BadSchema,
    BadId,
    TermCount(usize),
    SentenceCount(usize),
    SentenceLength(String),
    TermUnused(String),
    NotEnglish,
    TooLarge,
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PackError::BadSchema => write!(f, "unsupported or malformed pack schema"),
            PackError::BadId => write!(f, "pack id must match ^[a-z0-9-]{{3,48}}$"),
            PackError::TermCount(n) => write!(f, "{n} terms (need 10 to 100)"),
            PackError::SentenceCount(n) => write!(f, "{n} sentences (need 20 to 60)"),
            PackError::SentenceLength(id) => write!(f, "sentence {id} must have 6 to 30 words"),
            PackError::TermUnused(t) => write!(f, "term \"{t}\" is not used in any sentence"),
            PackError::NotEnglish => write!(f, "only English packs are supported"),
            PackError::TooLarge => write!(f, "pack is larger than {} bytes", MAX_PACK_BYTES),
        }
    }
}

fn describe(errors: &[PackError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

fn valid_id(id: &str) -> bool {
    (3..=48).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Spec section 7 rules.
pub fn validate(pack: &Pack) -> Result<(), Vec<PackError>> {
    let mut errors = Vec::new();
    if pack.schema != PACK_SCHEMA {
        errors.push(PackError::BadSchema);
    }
    if !valid_id(&pack.id) {
        errors.push(PackError::BadId);
    }
    if pack.language != "en" {
        errors.push(PackError::NotEnglish);
    }
    if !(10..=100).contains(&pack.terms.len()) {
        errors.push(PackError::TermCount(pack.terms.len()));
    }
    if !(20..=60).contains(&pack.sentences.len()) {
        errors.push(PackError::SentenceCount(pack.sentences.len()));
    }
    let mut seen = HashSet::new();
    for s in &pack.sentences {
        // Sentence ids key the recorded status, so they must be unique.
        if !seen.insert(s.id.as_str()) {
            errors.push(PackError::BadSchema);
        }
        if !(6..=30).contains(&s.text.split_whitespace().count()) {
            errors.push(PackError::SentenceLength(s.id.clone()));
        }
    }
    let all_text = pack
        .sentences
        .iter()
        .map(|s| s.text.to_lowercase())
        .collect::<Vec<_>>()
        .join("\n");
    for t in &pack.terms {
        let t_trim = t.trim();
        if t_trim.is_empty() || !all_text.contains(&t_trim.to_lowercase()) {
            errors.push(PackError::TermUnused(t.clone()));
        }
    }
    if serde_json::to_vec(pack).map_or(true, |b| b.len() as u64 > MAX_PACK_BYTES) {
        errors.push(PackError::TooLarge);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Every fifth sentence (index 4, 9, ...) is held out as a test sentence.
pub fn split_for_index(i: usize) -> Split {
    if i % 5 == 4 {
        Split::Test
    } else {
        Split::Train
    }
}

/// User words first, then the terms of enabled packs; case-insensitive dedup.
pub fn effective_custom_words(
    user_words: &[String],
    packs: &[Pack],
    enabled: &[String],
) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let pack_terms = packs
        .iter()
        .filter(|p| enabled.contains(&p.id))
        .flat_map(|p| p.terms.iter());
    for w in user_words.iter().chain(pack_terms) {
        if seen.insert(w.to_lowercase()) {
            out.push(w.clone());
        }
    }
    out
}

/// Unrecorded sentences of a pack, with the split fixed by position in the whole pack.
pub fn pending_sentences(pack: &Pack, recorded: &HashSet<String>) -> Vec<PendingSentence> {
    pack.sentences
        .iter()
        .enumerate()
        .filter(|(_, s)| !recorded.contains(&s.id))
        .map(|(i, s)| PendingSentence {
            sentence_id: Some(s.id.clone()),
            text: s.text.clone(),
            source: SampleSource::Pack {
                pack_id: pack.id.clone(),
            },
            split: split_for_index(i),
        })
        .collect()
}

/// Rebuilds a sentence the frontend asked to record from what the backend
/// knows: text, split and source come from `sentence_id`, never from the
/// request. The request's source only names where to look (General corpus or
/// one pack). Unknown ids, and any other source, are `bad_sentence`.
pub fn resolve_sentence(
    requested: &PendingSentence,
    corpus: &[super::corpus::CorpusSentence],
    pack: impl FnOnce(&str) -> Option<Pack>,
) -> Result<PendingSentence, String> {
    let bad = || "bad_sentence".to_string();
    let id = requested.sentence_id.as_deref().ok_or_else(bad)?;
    match &requested.source {
        SampleSource::General => {
            let s = corpus.iter().find(|s| s.id == id).ok_or_else(bad)?;
            Ok(PendingSentence {
                sentence_id: Some(s.id.clone()),
                text: s.text.clone(),
                source: SampleSource::General,
                split: if s.test { Split::Test } else { Split::Train },
            })
        }
        SampleSource::Pack { pack_id } => {
            let pack = pack(pack_id).ok_or_else(bad)?;
            let i = pack
                .sentences
                .iter()
                .position(|s| s.id == id)
                .ok_or_else(bad)?;
            Ok(PendingSentence {
                sentence_id: Some(id.to_string()),
                text: pack.sentences[i].text.clone(),
                source: SampleSource::Pack { pack_id: pack.id },
                split: split_for_index(i),
            })
        }
        SampleSource::Correction => Err(bad()),
    }
}

/// `recorded` maps pack id to the sentence ids already recorded for it.
pub fn summaries(
    packs: &[Pack],
    enabled: &[String],
    recorded: &HashMap<String, HashSet<String>>,
) -> Vec<PackSummary> {
    packs
        .iter()
        .map(|p| {
            let done = recorded.get(&p.id);
            PackSummary {
                id: p.id.clone(),
                title: p.title.clone(),
                source: p.source,
                enabled: enabled.contains(&p.id),
                recorded: p
                    .sentences
                    .iter()
                    .filter(|s| done.is_some_and(|d| d.contains(&s.id)))
                    .count() as u32,
                total: p.sentences.len() as u32,
            }
        })
        .collect()
}

/// Packs are read for every transcription when any is enabled, so keep them in memory.
/// Every `PackRepo` write clears it.
struct PackCache(Mutex<Option<Vec<Pack>>>);

impl PackCache {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn invalidate(&self) {
        if let Ok(mut c) = self.0.lock() {
            *c = None;
        }
    }

    /// User words plus enabled pack terms; `load` runs only when the cache is empty.
    /// Falls back to the user words alone if the packs cannot be loaded.
    fn words(
        &self,
        load: impl FnOnce() -> Result<Vec<Pack>>,
        user_words: &[String],
        enabled: &[String],
    ) -> Vec<String> {
        if enabled.is_empty() {
            return user_words.to_vec();
        }
        let Ok(mut cache) = self.0.lock() else {
            return user_words.to_vec();
        };
        if cache.is_none() {
            match load() {
                Ok(packs) => *cache = Some(packs),
                Err(e) => {
                    log::warn!("Could not load packs: {e:#}");
                    return user_words.to_vec();
                }
            }
        }
        effective_custom_words(user_words, cache.as_deref().unwrap_or(&[]), enabled)
    }
}

static CACHE: PackCache = PackCache::new();

pub fn invalidate_cache() {
    CACHE.invalidate();
}

pub struct PackRepo {
    dir: PathBuf,
}

impl PackRepo {
    pub fn open(dir: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    fn path_for(&self, id: &str) -> Result<PathBuf> {
        if !valid_id(id) {
            bail!("invalid pack id");
        }
        Ok(self.dir.join(format!("{id}.json")))
    }

    fn read(path: &Path) -> Result<Pack> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_slice(&raw).with_context(|| format!("parsing {}", path.display()))
    }

    /// Installed packs sorted by id. Unreadable or invalid files are skipped.
    pub fn list(&self) -> Result<Vec<Pack>> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&self.dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            match Self::read(&path) {
                Ok(p) if validate(&p).is_ok() => out.push(p),
                Ok(_) => log::warn!("Skipping invalid pack {}", path.display()),
                Err(e) => log::warn!("Skipping pack: {e:#}"),
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    pub fn get(&self, id: &str) -> Result<Option<Pack>> {
        let Ok(path) = self.path_for(id) else {
            return Ok(None);
        };
        if !path.exists() {
            return Ok(None);
        }
        Self::read(&path).map(Some)
    }

    /// Writes `<id>.json` only after `validate` passes.
    pub fn install(&self, pack: &Pack) -> Result<()> {
        validate(pack).map_err(|e| anyhow!("invalid pack: {}", describe(&e)))?;
        let path = self.path_for(&pack.id)?;
        let tmp = self.dir.join(format!("{}.json.tmp", pack.id));
        std::fs::write(&tmp, serde_json::to_vec_pretty(pack)?)?;
        std::fs::rename(&tmp, path)?;
        invalidate_cache();
        Ok(())
    }

    pub fn remove(&self, id: &str) -> Result<()> {
        let path = self.path_for(id)?;
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        invalidate_cache();
        Ok(())
    }

    pub fn export(&self, id: &str, dest: &Path) -> Result<()> {
        let pack = self
            .get(id)?
            .ok_or_else(|| anyhow!("pack not found: {id}"))?;
        let dir = dest.parent().filter(|p| !p.as_os_str().is_empty());
        let tmp = dir
            .unwrap_or(Path::new("."))
            .join(format!(".{id}.json.tmp"));
        std::fs::write(&tmp, serde_json::to_vec_pretty(&pack)?)?;
        std::fs::rename(&tmp, dest).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        Ok(())
    }

    /// Reads a pack file from outside the app. The result is always `Imported`.
    pub fn import(&self, src: &Path) -> Result<Pack> {
        if std::fs::metadata(src)?.len() > MAX_PACK_BYTES {
            bail!("{}", PackError::TooLarge);
        }
        let mut pack = Self::read(src)?;
        pack.source = PackSource::Imported;
        validate(&pack).map_err(|e| anyhow!("invalid pack: {}", describe(&e)))?;
        if self.path_for(&pack.id)?.exists() {
            bail!("pack_exists");
        }
        self.install(&pack)?;
        Ok(pack)
    }

    /// Copies bundled presets that are not installed yet; user edits are kept.
    pub fn install_presets(&self, presets: &[&str], removed: &[String]) -> Result<()> {
        for raw in presets {
            let result = serde_json::from_str::<Pack>(raw)
                .map_err(anyhow::Error::from)
                .and_then(|p| {
                    if removed.contains(&p.id) || self.path_for(&p.id)?.exists() {
                        Ok(())
                    } else {
                        self.install(&p)
                    }
                });
            if let Err(e) = result {
                log::warn!("Preset not installed: {e:#}");
            }
        }
        Ok(())
    }
}

fn packs_dir(app: &tauri::AppHandle) -> Result<PathBuf> {
    Ok(super::voice_dir(app)?.join("packs"))
}

pub fn repo(app: &tauri::AppHandle) -> Result<PackRepo> {
    PackRepo::open(packs_dir(app)?)
}

/// The bundled presets, embedded so they exist in dev and release builds alike.
pub const EMBEDDED_PRESETS: [&str; 4] = [
    include_str!("../../resources/packs/software-dev.json"),
    include_str!("../../resources/packs/medical.json"),
    include_str!("../../resources/packs/business-meetings.json"),
    include_str!("../../resources/packs/academic-research.json"),
];

/// Installs the bundled presets that are missing. Call at startup.
pub fn install_presets(app: &tauri::AppHandle) -> Result<()> {
    repo(app)?.install_presets(&EMBEDDED_PRESETS, &get_settings(app).voice_removed_presets)
}

/// The custom words used for transcription: the user's list plus the terms of
/// enabled packs. Falls back to the user's list if packs can't be read.
pub fn effective_for_app(
    app: &tauri::AppHandle,
    user_words: &[String],
    enabled: &[String],
) -> Vec<String> {
    CACHE.words(|| repo(app)?.list(), user_words, enabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: [&str; 4] = [
        "software-dev",
        "medical",
        "business-meetings",
        "academic-research",
    ];

    fn presets_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources/packs")
    }

    fn load_preset(id: &str) -> Pack {
        let raw = std::fs::read_to_string(presets_dir().join(format!("{id}.json"))).unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    fn sample_pack() -> Pack {
        let mut p = load_preset("software-dev");
        p.id = "test-pack".into();
        p.source = PackSource::Generated;
        p
    }

    fn repo() -> (tempfile::TempDir, PackRepo) {
        let d = tempfile::tempdir().unwrap();
        let r = PackRepo::open(d.path().join("packs")).unwrap();
        (d, r)
    }

    #[test]
    fn presets_are_valid() {
        for id in IDS {
            let p = load_preset(id);
            assert_eq!(p.id, id);
            assert_eq!(p.source, PackSource::Preset);
            assert_eq!((p.terms.len(), p.sentences.len()), (40, 30));
            assert_eq!(validate(&p), Ok(()), "{id}");
        }
    }

    #[test]
    fn library_index_hashes_match_files() {
        use sha2::{Digest, Sha256};
        let lib = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../pack-library");
        let index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(lib.join("index.json")).unwrap()).unwrap();
        assert_eq!(index["schema"], 1);
        let entries = index["packs"].as_array().unwrap();
        assert_eq!(entries.len(), 4);
        for e in entries {
            let bytes = std::fs::read(lib.join(e["path"].as_str().unwrap())).unwrap();
            let hex: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(e["sha256"].as_str().unwrap(), hex, "{}", e["id"]);
            let pack: Pack = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(pack.id, e["id"].as_str().unwrap());
            assert_eq!(pack.terms.len() as u64, e["terms_count"].as_u64().unwrap());
            assert_eq!(
                pack.sentences.len() as u64,
                e["sentences_count"].as_u64().unwrap()
            );
            // The library copy is the same content as the bundled preset.
            assert_eq!(pack, load_preset(&pack.id));
        }
    }

    #[test]
    fn rejects_bad_id_with_dotdot() {
        let mut p = sample_pack();
        p.id = "../evil".into();
        assert!(validate(&p).unwrap_err().contains(&PackError::BadId));
    }

    #[test]
    fn rejects_unused_term() {
        let mut p = sample_pack();
        p.terms.push("zyxwvutsrq".into());
        let errs = validate(&p).unwrap_err();
        assert!(errs.contains(&PackError::TermUnused("zyxwvutsrq".into())));
    }

    #[test]
    fn rejects_sentence_too_long() {
        let mut p = sample_pack();
        p.sentences[0].text = vec!["word"; 31].join(" ");
        let id = p.sentences[0].id.clone();
        assert!(validate(&p)
            .unwrap_err()
            .contains(&PackError::SentenceLength(id)));
    }

    #[test]
    fn rejects_counts_and_language() {
        let mut p = sample_pack();
        p.language = "fr".into();
        p.terms.truncate(9);
        p.sentences.truncate(19);
        let errs = validate(&p).unwrap_err();
        assert!(errs.contains(&PackError::NotEnglish));
        assert!(errs.contains(&PackError::TermCount(9)));
        assert!(errs.contains(&PackError::SentenceCount(19)));
    }

    #[test]
    fn import_rejects_oversized_file() {
        let (d, r) = repo();
        let big = d.path().join("big.json");
        std::fs::write(&big, vec![b' '; 600 * 1024]).unwrap();
        assert!(r.import(&big).is_err());
        assert!(r.list().unwrap().is_empty());
    }

    #[test]
    fn install_writes_only_inside_dir() {
        let (d, r) = repo();
        let mut evil = sample_pack();
        evil.id = "../evil".into();
        assert!(r.install(&evil).is_err());
        assert!(!d.path().join("evil.json").exists());
        assert!(r.get("../evil").unwrap().is_none());
        assert!(r.remove("../evil").is_err());
        r.install(&sample_pack()).unwrap();
        let names: Vec<_> = std::fs::read_dir(d.path().join("packs"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec!["test-pack.json"]);
        assert_eq!(r.list().unwrap(), vec![sample_pack()]);
        r.remove("test-pack").unwrap();
        assert!(r.list().unwrap().is_empty());
    }

    fn words_pack(id: &str, terms: &[&str]) -> Pack {
        let mut p = sample_pack();
        p.id = id.into();
        p.terms = terms.iter().map(|s| s.to_string()).collect();
        p
    }

    #[test]
    fn effective_words_user_first_and_dedup() {
        let packs = vec![words_pack("aaa", &["kubectl", "Helm"])];
        let out = effective_custom_words(&["Kubectl".into()], &packs, &["aaa".into()]);
        assert_eq!(out, vec!["Kubectl".to_string(), "Helm".to_string()]);
    }

    #[test]
    fn disabled_pack_terms_excluded() {
        let packs = vec![words_pack("aaa", &["Helm"]), words_pack("bbb", &["Istio"])];
        let out = effective_custom_words(&["x".into()], &packs, &["bbb".into()]);
        assert_eq!(out, vec!["x".to_string(), "Istio".to_string()]);
        assert_eq!(
            effective_custom_words(&["x".into()], &packs, &[]),
            vec!["x"]
        );
    }

    #[test]
    fn split_every_fifth_is_test() {
        let tests: Vec<usize> = (0..30)
            .filter(|i| split_for_index(*i) == Split::Test)
            .collect();
        assert_eq!(tests, vec![4, 9, 14, 19, 24, 29]);
    }

    #[test]
    fn pending_excludes_recorded_and_keeps_split_positions() {
        let p = sample_pack();
        let recorded: HashSet<String> =
            [p.sentences[0].id.clone(), p.sentences[4].id.clone()].into();
        let pend = pending_sentences(&p, &recorded);
        assert_eq!(pend.len(), 28);
        assert_eq!(
            pend[0].sentence_id.as_deref(),
            Some(p.sentences[1].id.as_str())
        );
        let tests = pend.iter().filter(|s| s.split == Split::Test).count();
        assert_eq!(tests, 5);
        assert_eq!(
            pend[0].source,
            SampleSource::Pack {
                pack_id: "test-pack".into()
            }
        );
        let map: HashMap<String, HashSet<String>> = [("test-pack".to_string(), recorded)].into();
        let s = summaries(&[p], &["test-pack".into()], &map);
        assert_eq!((s[0].recorded, s[0].total, s[0].enabled), (2, 30, true));
    }

    #[test]
    fn export_then_import_roundtrip_sets_imported() {
        let (d, r) = repo();
        r.install(&sample_pack()).unwrap();
        let dest = d.path().join("out.json");
        r.export("test-pack", &dest).unwrap();
        r.remove("test-pack").unwrap();
        let back = r.import(&dest).unwrap();
        assert_eq!(back.source, PackSource::Imported);
        let mut expected = sample_pack();
        expected.source = PackSource::Imported;
        assert_eq!(back, expected);
        assert_eq!(r.get("test-pack").unwrap(), Some(expected));
    }

    #[test]
    fn install_presets_only_when_missing() {
        let (_d, r) = repo();
        r.install_presets(&EMBEDDED_PRESETS, &[]).unwrap();
        assert_eq!(r.list().unwrap().len(), 4);
        let mut changed = r.get("medical").unwrap().unwrap();
        changed.title = "My edit".into();
        r.install(&changed).unwrap();
        r.install_presets(&EMBEDDED_PRESETS, &[]).unwrap();
        assert_eq!(r.get("medical").unwrap().unwrap().title, "My edit");
    }

    fn claimed(id: Option<&str>, source: SampleSource, split: Split) -> PendingSentence {
        PendingSentence {
            sentence_id: id.map(String::from),
            text: "forged text".into(),
            source,
            split,
        }
    }

    #[test]
    fn resolve_sentence_ignores_claimed_split_and_text() {
        let corpus = vec![
            super::super::corpus::CorpusSentence {
                id: "g1".into(),
                text: "real general".into(),
                tags: vec![],
                test: true,
            },
            super::super::corpus::CorpusSentence {
                id: "g2".into(),
                text: "real train".into(),
                tags: vec![],
                test: false,
            },
        ];
        let r = resolve_sentence(
            &claimed(Some("g1"), SampleSource::General, Split::Train),
            &corpus,
            |_| None,
        )
        .unwrap();
        assert_eq!((r.split, r.text.as_str()), (Split::Test, "real general"));
        let r = resolve_sentence(
            &claimed(Some("g2"), SampleSource::General, Split::Test),
            &corpus,
            |_| None,
        )
        .unwrap();
        assert_eq!(r.split, Split::Train);

        let pack = sample_pack();
        let want = split_for_index(4);
        let id = pack.sentences[4].id.clone();
        let r = resolve_sentence(
            &claimed(
                Some(&id),
                SampleSource::Pack {
                    pack_id: pack.id.clone(),
                },
                Split::Train,
            ),
            &corpus,
            |_| Some(pack.clone()),
        )
        .unwrap();
        assert_eq!(r.split, want);
        assert_eq!(r.text, pack.sentences[4].text);
    }

    #[test]
    fn resolve_sentence_rejects_unknown_ids_and_sources() {
        let bad = Err("bad_sentence".to_string());
        let pack = sample_pack();
        for req in [
            claimed(None, SampleSource::General, Split::Train),
            claimed(Some("nope"), SampleSource::General, Split::Train),
            claimed(Some("g1"), SampleSource::Correction, Split::Train),
            claimed(
                Some("nope"),
                SampleSource::Pack {
                    pack_id: pack.id.clone(),
                },
                Split::Train,
            ),
            claimed(
                Some(&pack.sentences[0].id),
                SampleSource::Pack {
                    pack_id: "other-pack".into(),
                },
                Split::Train,
            ),
        ] {
            let p = pack.clone();
            let got = resolve_sentence(&req, &[], |id| (id == p.id).then(|| p.clone()));
            assert_eq!(got, bad, "{req:?}");
        }
    }

    #[test]
    fn install_presets_skips_removed_ids() {
        let (_d, r) = repo();
        r.install_presets(&EMBEDDED_PRESETS, &["medical".to_string()])
            .unwrap();
        assert_eq!(r.list().unwrap().len(), 3);
        assert!(r.get("medical").unwrap().is_none());
    }

    #[test]
    fn embedded_presets_parse_and_validate() {
        let ids: Vec<String> = EMBEDDED_PRESETS
            .iter()
            .map(|raw| {
                let p: Pack = serde_json::from_str(raw).unwrap();
                assert_eq!(validate(&p), Ok(()));
                p.id
            })
            .collect();
        assert_eq!(ids, IDS);
    }

    #[test]
    fn import_rejects_existing_id() {
        let (d, r) = repo();
        r.install(&sample_pack()).unwrap();
        let src = d.path().join("in.json");
        std::fs::write(&src, serde_json::to_vec(&sample_pack()).unwrap()).unwrap();
        let err = r.import(&src).unwrap_err();
        assert_eq!(err.to_string(), "pack_exists");
        assert_eq!(
            r.get("test-pack").unwrap().unwrap().source,
            PackSource::Generated
        );
    }

    #[test]
    fn invalid_import_writes_nothing() {
        let (d, r) = repo();
        let mut bad = sample_pack();
        bad.terms.push("zyxwvutsrq".into());
        let src = d.path().join("bad.json");
        std::fs::write(&src, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(r.import(&src).is_err());
        let garbage = d.path().join("garbage.json");
        std::fs::write(&garbage, b"not json").unwrap();
        assert!(r.import(&garbage).is_err());
        assert_eq!(
            std::fs::read_dir(d.path().join("packs")).unwrap().count(),
            0
        );
    }

    #[test]
    fn export_leaves_no_temp_file() {
        let (d, r) = repo();
        r.install(&sample_pack()).unwrap();
        let out = d.path().join("outdir");
        std::fs::create_dir(&out).unwrap();
        r.export("test-pack", &out.join("x.json")).unwrap();
        let names: Vec<_> = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec!["x.json"]);
    }

    #[test]
    fn cache_merges_enabled_terms_and_reloads_after_invalidate() {
        let cache = PackCache::new();
        let loads = std::cell::Cell::new(0);
        let load = |terms: &'static [&'static str]| {
            let loads = &loads;
            move || {
                loads.set(loads.get() + 1);
                Ok(vec![words_pack("aaa", terms)])
            }
        };
        let user = vec!["Mine".to_string()];
        let on = vec!["aaa".to_string()];
        assert_eq!(
            cache.words(load(&["Helm"]), &user, &on),
            vec!["Mine", "Helm"]
        );
        // Cached: the loader's new content is not seen.
        assert_eq!(
            cache.words(load(&["Istio"]), &user, &on),
            vec!["Mine", "Helm"]
        );
        assert_eq!(loads.get(), 1);
        cache.invalidate();
        assert_eq!(
            cache.words(load(&["Istio"]), &user, &on),
            vec!["Mine", "Istio"]
        );
        // Nothing enabled: no load, user words only.
        assert_eq!(cache.words(load(&["X"]), &user, &[]), vec!["Mine"]);
        assert_eq!(loads.get(), 2);
        // A failing load falls back to user words.
        cache.invalidate();
        let out = cache.words(|| Err(anyhow!("boom")), &user, &on);
        assert_eq!(out, vec!["Mine"]);
    }
}
