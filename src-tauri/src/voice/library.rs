//! Community pack library hosted on GitHub: a small JSON index plus pack files.
//! Everything downloaded is size-capped, hash-checked and validated before install.

use super::packs::{self, Pack, PackSource, MAX_PACK_BYTES};
use anyhow::{bail, Result};
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use specta::Type;
use std::sync::Mutex;
use std::time::Duration;
use tauri::AppHandle;

pub const PACK_LIBRARY_INDEX_URL: &str =
    "https://raw.githubusercontent.com/attune-voice/attune/main/pack-library/index.json";

const MAX_INDEX_BYTES: u64 = 256 * 1024;
const TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct LibraryEntry {
    pub id: String,
    pub title: String,
    pub description: String,
    #[serde(default)]
    pub terms_count: u32,
    #[serde(default)]
    pub sentences_count: u32,
    pub path: String,
    pub sha256: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct LibraryIndex {
    pub schema: u32,
    pub packs: Vec<LibraryEntry>,
}

/// Failure of a library operation. `code` is the stable string sent to the UI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LibError {
    Network,
    TooLarge,
    BadIndex,
    NotFound,
    HashMismatch,
    InvalidPack,
    PackExists,
}

impl LibError {
    pub fn code(self) -> &'static str {
        match self {
            LibError::Network => "network",
            LibError::TooLarge => "too_large",
            LibError::BadIndex => "bad_index",
            LibError::NotFound => "not_found",
            LibError::HashMismatch => "hash_mismatch",
            LibError::InvalidPack => "invalid_pack",
            LibError::PackExists => "pack_exists",
        }
    }
}

pub fn parse_index(json: &str) -> Result<LibraryIndex> {
    let index: LibraryIndex = serde_json::from_str(json)?;
    if index.schema != 1 {
        bail!("unsupported library schema {}", index.schema);
    }
    Ok(index)
}

/// Resolves `path` against the directory of `index_url`. Only plain relative
/// `.json` paths are allowed: every segment is `[A-Za-z0-9._-]+`, never `.` or
/// `..`, so encoded tricks such as `%2e%2e` are rejected too.
pub fn resolve_url(index_url: &str, path: &str) -> Result<String> {
    let segment_ok = |seg: &str| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    if !path.ends_with(".json") || !path.split('/').all(segment_ok) {
        bail!("unsafe library path: {path}");
    }
    if !index_url.contains("://") {
        bail!("index url has no scheme");
    }
    // Drop any query or fragment before taking the directory.
    let clean = index_url.split(['?', '#']).next().unwrap_or(index_url);
    let Some(slash) = clean.rfind('/') else {
        bail!("index url has no directory");
    };
    Ok(format!("{}/{}", &clean[..slash], path))
}

/// Whether a URL may be fetched or followed: https only, with no userinfo
/// (`@`) in the authority. Plain http to localhost / 127.0.0.1 (optional
/// numeric port) is allowed in debug and test builds.
pub fn allowed_url(url: &str) -> bool {
    let Some((scheme, rest)) = url.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    if scheme.eq_ignore_ascii_case("https") {
        return true;
    }
    if !scheme.eq_ignore_ascii_case("http") || !cfg!(any(debug_assertions, test)) {
        return false;
    }
    ["localhost", "127.0.0.1"].iter().any(|host| {
        authority
            .strip_prefix(host)
            .is_some_and(|tail| match tail.strip_prefix(':') {
                None => tail.is_empty(),
                Some(port) => !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()),
            })
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Existing {
    Missing,
    Unreadable,
    Present(PackSource),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InstallPlan {
    Install,
    Replace,
    Exists,
}

/// An existing Library pack is updated; an unreadable file is repaired;
/// anything else the user owns is never overwritten.
pub fn plan_install(existing: Existing) -> InstallPlan {
    match existing {
        Existing::Missing => InstallPlan::Install,
        Existing::Unreadable | Existing::Present(PackSource::Library) => InstallPlan::Replace,
        Existing::Present(_) => InstallPlan::Exists,
    }
}

pub fn verify_sha256(bytes: &[u8], expected_hex: &str) -> bool {
    let digest = Sha256::digest(bytes);
    let actual: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    actual.eq_ignore_ascii_case(expected_hex.trim())
}

pub fn find_entry<'a>(index: &'a LibraryIndex, id: &str) -> Result<&'a LibraryEntry, LibError> {
    index
        .packs
        .iter()
        .find(|e| e.id == id)
        .ok_or(LibError::NotFound)
}

/// Verifies the hash, parses and validates the downloaded pack, and marks it
/// as a Library pack.
pub fn pack_from_bytes(entry: &LibraryEntry, bytes: &[u8]) -> Result<Pack, LibError> {
    if !verify_sha256(bytes, &entry.sha256) {
        return Err(LibError::HashMismatch);
    }
    let mut pack: Pack = serde_json::from_slice(bytes).map_err(|e| {
        log::warn!("Library pack {} did not parse: {e}", entry.id);
        LibError::InvalidPack
    })?;
    if pack.id != entry.id {
        log::warn!(
            "Library pack id {} does not match entry {}",
            pack.id,
            entry.id
        );
        return Err(LibError::InvalidPack);
    }
    pack.source = PackSource::Library;
    packs::validate(&pack).map_err(|e| {
        log::warn!("Library pack {} is invalid: {e:?}", entry.id);
        LibError::InvalidPack
    })?;
    Ok(pack)
}

/// Collects a body stream, failing as soon as it exceeds `cap` bytes.
pub async fn read_capped<S, B, E>(mut stream: S, cap: u64) -> Result<Vec<u8>, LibError>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| {
            log::warn!("Library download failed: {e}");
            LibError::Network
        })?;
        if out.len() as u64 + chunk.as_ref().len() as u64 > cap {
            return Err(LibError::TooLarge);
        }
        out.extend_from_slice(chunk.as_ref());
    }
    Ok(out)
}

/// Redirect policy: at most 5 hops, and only to allowed URLs.
pub fn redirect_ok(previous_hops: usize, url: &str) -> bool {
    previous_hops < 5 && allowed_url(url)
}

fn make_client() -> Result<reqwest::Client, LibError> {
    let policy = reqwest::redirect::Policy::custom(|attempt| {
        if redirect_ok(attempt.previous().len(), attempt.url().as_str()) {
            attempt.follow()
        } else {
            attempt.stop()
        }
    });
    reqwest::Client::builder()
        .timeout(TIMEOUT)
        .redirect(policy)
        .build()
        .map_err(|e| {
            log::warn!("Library client failed: {e}");
            LibError::Network
        })
}

async fn download(client: &reqwest::Client, url: &str, cap: u64) -> Result<Vec<u8>, LibError> {
    if !allowed_url(url) {
        log::warn!("Library url refused: {url}");
        return Err(LibError::BadIndex);
    }
    let net = |e: reqwest::Error| {
        log::warn!("Library request to {url} failed: {e}");
        LibError::Network
    };
    let resp = client.get(url).send().await.map_err(net)?;
    if !resp.status().is_success() {
        // Includes a refused redirect (3xx left unfollowed).
        log::warn!("Library request to {url} returned {}", resp.status());
        return Err(LibError::Network);
    }
    if resp.content_length().is_some_and(|n| n > cap) {
        return Err(LibError::TooLarge);
    }
    read_capped(Box::pin(resp.bytes_stream()), cap).await
}

fn index_url(app: &AppHandle) -> Result<String, LibError> {
    let url = crate::settings::get_settings(app)
        .pack_library_url
        .filter(|u| !u.trim().is_empty())
        .map(|u| u.trim().to_string())
        .unwrap_or_else(|| PACK_LIBRARY_INDEX_URL.to_string());
    if allowed_url(&url) {
        Ok(url)
    } else {
        log::warn!("pack_library_url must be https: {url}");
        Err(LibError::BadIndex)
    }
}

async fn fetch_index(client: &reqwest::Client, url: &str) -> Result<LibraryIndex, LibError> {
    let bytes = download(client, url, MAX_INDEX_BYTES).await?;
    let text = std::str::from_utf8(&bytes).map_err(|_| LibError::BadIndex)?;
    parse_index(text).map_err(|e| {
        log::warn!("Bad library index: {e:#}");
        LibError::BadIndex
    })
}

#[tauri::command]
#[specta::specta]
pub async fn voice_library_index(app: AppHandle) -> Result<Vec<LibraryEntry>, String> {
    let run = async {
        let url = index_url(&app)?;
        fetch_index(&make_client()?, &url).await
    };
    run.await
        .map(|index| index.packs)
        .map_err(|e| e.code().to_string())
}

/// Serializes check-and-install (enough for a single-user app).
static INSTALL_LOCK: Mutex<()> = Mutex::new(());

async fn install(app: &AppHandle, id: &str) -> Result<Pack, LibError> {
    let url = index_url(app)?;
    let client = make_client()?;
    let index = fetch_index(&client, &url).await?;
    let entry = find_entry(&index, id)?;
    let pack_url = resolve_url(&url, &entry.path).map_err(|e| {
        log::warn!("Library entry {id}: {e:#}");
        LibError::BadIndex
    })?;
    let bytes = download(&client, &pack_url, MAX_PACK_BYTES).await?;
    let pack = pack_from_bytes(entry, &bytes)?;
    let repo = packs::repo(app).map_err(|e| {
        log::warn!("Pack repo unavailable: {e:#}");
        LibError::InvalidPack
    })?;
    let _guard = INSTALL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let existing = match repo.get(&pack.id) {
        Ok(None) => Existing::Missing,
        Ok(Some(p)) => Existing::Present(p.source),
        Err(e) => {
            log::warn!("Existing pack {} unreadable, repairing: {e:#}", pack.id);
            Existing::Unreadable
        }
    };
    if plan_install(existing) == InstallPlan::Exists {
        return Err(LibError::PackExists);
    }
    repo.install(&pack).map_err(|e| {
        log::warn!("Installing library pack failed: {e:#}");
        LibError::InvalidPack
    })?;
    Ok(pack)
}

/// Downloads, verifies and installs a library pack. An installed Library pack
/// with the same id is replaced; any other pack with that id blocks it.
#[tauri::command]
#[specta::specta]
pub async fn voice_install_from_library(app: AppHandle, id: String) -> Result<Pack, String> {
    install(&app, &id).await.map_err(|e| e.code().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;

    fn entry_for(pack_json: &str) -> LibraryEntry {
        let digest = Sha256::digest(pack_json.as_bytes());
        LibraryEntry {
            id: "software-dev".into(),
            title: "t".into(),
            description: "d".into(),
            terms_count: 0,
            sentences_count: 0,
            path: "packs/software-dev.json".into(),
            sha256: digest.iter().map(|b| format!("{b:02x}")).collect(),
        }
    }

    const REPO_PACK: &str = include_str!("../../../pack-library/packs/software-dev.json");

    #[test]
    fn parses_repo_index() {
        let idx = parse_index(include_str!("../../../pack-library/index.json")).unwrap();
        assert_eq!(idx.schema, 1);
        assert!(idx.packs.len() >= 4);
        assert!(idx.packs.iter().any(|p| p.id == "software-dev"));
    }

    #[test]
    fn repo_index_hashes_match_files() {
        let idx = parse_index(include_str!("../../../pack-library/index.json")).unwrap();
        let e = find_entry(&idx, "software-dev").unwrap();
        assert!(pack_from_bytes(e, REPO_PACK.as_bytes()).is_ok());
    }

    #[test]
    fn resolve_joins_relative_path() {
        assert_eq!(
            resolve_url("https://h.example/a/b/index.json", "packs/x.json").unwrap(),
            "https://h.example/a/b/packs/x.json"
        );
    }

    #[test]
    fn resolve_rejects_dotdot_and_absolute() {
        let base = "https://h.example/a/index.json";
        for bad in [
            "../x.json",
            "packs/../../x.json",
            "/x.json",
            "\\x.json",
            "packs\\x.json",
            "https://evil.example/x.json",
            "//evil.example/x.json",
            "x.json?a=1",
            "x.json#f",
            "packs/x.txt",
            "",
        ] {
            assert!(resolve_url(base, bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn resolve_rejects_encoded_and_dot_segments() {
        let base = "https://h.example/a/index.json";
        for bad in [
            "%2e%2e/x.json",
            "%2E%2e/x.json",
            "./x.json",
            "a/./x.json",
            "a/%2f/x.json",
            "a/b c/x.json",
        ] {
            assert!(resolve_url(base, bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn resolve_ignores_index_query_and_fragment() {
        assert_eq!(
            resolve_url("https://h.example/a/index.json?x=/y/z#f/g", "p/x.json").unwrap(),
            "https://h.example/a/p/x.json"
        );
    }

    #[test]
    fn url_policy() {
        assert!(allowed_url(PACK_LIBRARY_INDEX_URL));
        assert!(allowed_url("https://example.com/i.json"));
        assert!(!allowed_url("http://example.com/i.json"));
        assert!(!allowed_url("ftp://example.com/i.json"));
        assert!(!allowed_url("file:///etc/passwd"));
        assert!(!allowed_url("https:/example.com"));
        assert!(!allowed_url(""));
        // Localhost over http is allowed in debug and test builds only.
        assert!(allowed_url("http://localhost:8000/i.json"));
        assert!(allowed_url("http://127.0.0.1/i.json"));
        assert!(!allowed_url("http://localhost.evil.com/i.json"));
        assert!(!allowed_url("http://127.0.0.1.evil.com/i.json"));
        assert!(!allowed_url("http://localhost@evil.com/i.json"));
    }

    #[test]
    fn url_policy_rejects_userinfo_and_odd_ports() {
        for bad in [
            "http://localhost:1@evil.com/",
            "http://127.0.0.1:1@evil.com/",
            "http://localhost:80@evil.com",
            "https://user@evil.com/x.json",
            "http://localhost:abc/x.json",
            "http://localhost:/x.json",
        ] {
            assert!(!allowed_url(bad), "accepted {bad:?}");
        }
        assert!(allowed_url("http://localhost:8080/i.json"));
        assert!(allowed_url("HTTPS://raw.githubusercontent.com/a.json"));
    }

    #[test]
    fn redirect_policy() {
        assert!(redirect_ok(0, "https://example.com/x.json"));
        assert!(redirect_ok(4, "https://example.com/x.json"));
        assert!(!redirect_ok(5, "https://example.com/x.json"));
        assert!(!redirect_ok(0, "http://example.com/x.json"));
        assert!(!redirect_ok(0, "http://localhost:1@evil.com/"));
    }

    #[test]
    fn install_plan_decisions() {
        assert_eq!(plan_install(Existing::Missing), InstallPlan::Install);
        assert_eq!(plan_install(Existing::Unreadable), InstallPlan::Replace);
        assert_eq!(
            plan_install(Existing::Present(PackSource::Library)),
            InstallPlan::Replace
        );
        for src in [
            PackSource::Preset,
            PackSource::Generated,
            PackSource::Imported,
        ] {
            assert_eq!(plan_install(Existing::Present(src)), InstallPlan::Exists);
        }
    }

    #[test]
    fn sha_match_accepted() {
        let hex = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        assert!(verify_sha256(b"hello", hex));
        assert!(verify_sha256(b"hello", &hex.to_uppercase()));
    }

    #[test]
    fn sha_mismatch_rejected() {
        assert!(!verify_sha256(
            b"hellO",
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        ));
    }

    #[test]
    fn hash_mismatch_is_reported() {
        let entry = entry_for("something else");
        assert_eq!(
            pack_from_bytes(&entry, REPO_PACK.as_bytes()),
            Err(LibError::HashMismatch)
        );
    }

    #[test]
    fn id_mismatch_is_reported() {
        let mut entry = entry_for(REPO_PACK);
        entry.id = "other-pack".into();
        assert_eq!(
            pack_from_bytes(&entry, REPO_PACK.as_bytes()),
            Err(LibError::InvalidPack)
        );
    }

    #[test]
    fn pack_is_marked_library() {
        let pack = pack_from_bytes(&entry_for(REPO_PACK), REPO_PACK.as_bytes()).unwrap();
        assert_eq!(pack.source, PackSource::Library);
    }

    #[test]
    fn unknown_id_is_not_found() {
        let idx = parse_index(include_str!("../../../pack-library/index.json")).unwrap();
        assert_eq!(find_entry(&idx, "nope").unwrap_err(), LibError::NotFound);
    }

    #[test]
    fn invalid_json_is_invalid_pack() {
        let junk = "{}";
        assert_eq!(
            pack_from_bytes(&entry_for(junk), junk.as_bytes()),
            Err(LibError::InvalidPack)
        );
    }

    fn chunks(sizes: &[usize]) -> impl Stream<Item = Result<Vec<u8>, String>> + Unpin {
        stream::iter(
            sizes
                .iter()
                .map(|n| Ok(vec![0u8; *n]))
                .collect::<Vec<Result<Vec<u8>, String>>>(),
        )
    }

    #[test]
    fn read_capped_accepts_up_to_cap() {
        let out = tauri::async_runtime::block_on(read_capped(chunks(&[4, 6]), 10)).unwrap();
        assert_eq!(out.len(), 10);
    }

    #[test]
    fn read_capped_rejects_oversize_stream() {
        let r = tauri::async_runtime::block_on(read_capped(chunks(&[6, 6]), 10));
        assert_eq!(r, Err(LibError::TooLarge));
    }

    #[test]
    fn read_capped_stops_before_reading_more() {
        // The second chunk trips the cap; the endless tail must never be polled.
        let s = stream::iter(vec![Ok::<_, String>(vec![0u8; 8]), Ok(vec![0u8; 8])]).chain(
            stream::repeat_with(|| -> Result<Vec<u8>, String> { panic!("polled past the cap") }),
        );
        let r = tauri::async_runtime::block_on(read_capped(Box::pin(s), 10));
        assert_eq!(r, Err(LibError::TooLarge));
    }

    #[test]
    fn read_capped_maps_stream_error_to_network() {
        let s = stream::iter(vec![Err::<Vec<u8>, _>("boom".to_string())]);
        let r = tauri::async_runtime::block_on(read_capped(s, 10));
        assert_eq!(r, Err(LibError::Network));
    }
}
