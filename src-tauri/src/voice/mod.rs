pub mod corpus;
pub mod corrections;
pub mod generator;
pub mod history;
pub mod library;
pub mod overview;
pub mod packs;
pub mod quality;
pub mod session;
pub mod store;
pub mod trainer;
pub mod wer;

use std::path::PathBuf;

/// `<app data dir>/voice`, created if missing.
pub fn voice_dir(app: &tauri::AppHandle) -> anyhow::Result<PathBuf> {
    let dir = crate::portable::app_data_dir(app)
        .map_err(|e| anyhow::anyhow!("app data dir: {e}"))?
        .join("voice");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}
