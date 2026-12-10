//! Runs the Python trainer (`trainer/`, via `uv`) as a child process and
//! speaks its JSON-lines protocol. See spec §6.

use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::VecDeque;
use std::ffi::OsStr;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::path::BaseDirectory;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_notification::NotificationExt;
use tauri_specta::Event;

use super::history::{self, TrainingRecord};
use super::overview::can_train;
use super::session::VoiceSession;
use super::store::{Split, VoiceSample};
use super::voice_dir;
use crate::commands::models::switch_active_model;
use crate::managers::model::ModelManager;
use crate::notices::{self, Notice, NoticeCode, NoticeSource};
use crate::settings::get_settings;
use crate::tray_i18n::get_tray_translations;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct ProbeResult {
    /// `cuda`, `mps` or `cpu`.
    pub device: String,
    pub vram_gb: Option<f32>,
    pub ram_gb: f32,
    /// `small_en`, `base_en` or `vocab_only`.
    pub tier: String,
    pub eta_s: u64,
    pub needs_download: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Type)]
#[serde(rename_all = "snake_case")]
pub enum TrainStage {
    Setup,
    Download,
    Train,
    Convert,
    Evaluate,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
pub struct TrainResult {
    pub gguf_path: String,
    pub base_model: String,
    pub accuracy_before: f32,
    pub accuracy_base: f32,
    pub accuracy_after: f32,
}

/// One protocol line. Also the payload of the `voice-trainer-event` event.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Type)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TrainerEvent {
    Probe(ProbeResult),
    Progress {
        stage: TrainStage,
        pct: f32,
        eta_s: Option<u64>,
        message: Option<String>,
    },
    Done(TrainResult),
    Error {
        code: String,
        message: String,
    },
}

/// Non-JSON or unknown lines are `None`.
pub fn parse_line(line: &str) -> Option<TrainerEvent> {
    serde_json::from_str(line.trim()).ok()
}

/// `uv` on PATH, in `~/.local/bin`, `~/.cargo/bin` or (macOS) Homebrew's bin.
pub fn find_uv() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    dirs.extend(extra_uv_dirs(
        home.map(PathBuf::from).as_deref(),
        cfg!(target_os = "macos"),
    ));
    find_uv_in(&dirs)
}

/// Where the uv installers put it, which an app started from the Dock or
/// Start menu may not have on PATH.
pub fn extra_uv_dirs(home: Option<&Path>, macos: bool) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = home {
        dirs.push(home.join(".local").join("bin"));
        dirs.push(home.join(".cargo").join("bin"));
    }
    if macos {
        // Homebrew on Apple Silicon and on Intel.
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
    }
    dirs
}

/// The first dir containing `uv` / `uv.exe`.
pub fn find_uv_in(dirs: &[PathBuf]) -> Option<PathBuf> {
    let name = if cfg!(windows) { "uv.exe" } else { "uv" };
    dirs.iter().map(|d| d.join(name)).find(|p| p.is_file())
}

/// A new model must beat the current one by at least one point.
pub fn should_accept(before: f32, after: f32) -> bool {
    // Scores have one decimal; the epsilon absorbs f32 rounding (80.0 + 1.0 vs 81.0).
    after - before >= 1.0 - 1e-4
}

const MODEL_PREFIX: &str = "attune-voice-v";

/// `N` for `attune-voice-vN.gguf`.
fn model_version(file_name: &str) -> Option<u32> {
    file_name
        .strip_prefix(MODEL_PREFIX)?
        .strip_suffix(".gguf")?
        .parse()
        .ok()
}

/// `(N, file name)` for every `attune-voice-vN.gguf` in `dir`.
fn our_models(dir: &Path) -> Vec<(u32, String)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            model_version(&name).map(|n| (n, name))
        })
        .collect()
}

/// `attune-voice-v{N+1}.gguf`, N the highest version in `models_dir`.
pub fn next_model_file(models_dir: &Path) -> (String, PathBuf) {
    let next = our_models(models_dir)
        .iter()
        .map(|(n, _)| *n)
        .max()
        .unwrap_or(0)
        + 1;
    let id = format!("{MODEL_PREFIX}{next}");
    let path = models_dir.join(format!("{id}.gguf"));
    (id, path)
}

/// Keeps the `keep` newest `attune-voice-v*.gguf` files and `in_use`.
pub fn prune_models(models_dir: &Path, keep: usize, in_use: &str) -> anyhow::Result<()> {
    let mut models = our_models(models_dir);
    models.sort_by_key(|m| std::cmp::Reverse(m.0));
    let in_use_file = format!("{in_use}.gguf");
    for (_, name) in models.into_iter().skip(keep) {
        if name != in_use_file {
            // A file still held open (e.g. by the transcription worker) stays
            // until a later prune.
            if let Err(e) = std::fs::remove_file(models_dir.join(&name)) {
                log::warn!("Failed to remove old voice model {name}: {e}");
            }
        }
    }
    Ok(())
}

/// Removes leftover job folders in `voice/jobs`; the cached base GGUFs there stay.
pub fn cleanup_stale_jobs(voice_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(voice_dir.join("jobs")) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Err(e) = std::fs::remove_dir_all(&path) {
                log::warn!("Failed to remove stale trainer job {}: {e}", path.display());
            }
        }
    }
}

/// The trainer project when running from the source tree.
pub fn dev_trainer_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|root| root.join("trainer"))
        .unwrap_or_else(|| PathBuf::from("trainer"))
}

/// `small_en` / `base_en` to the Hugging Face base model.
pub fn base_model_for_tier(tier: &str) -> Option<&'static str> {
    match tier {
        "small_en" => Some("openai/whisper-small.en"),
        "base_en" => Some("openai/whisper-base.en"),
        _ => None,
    }
}

/// Seconds of audio in 16 kHz wavs; unreadable files count as 0.
pub fn audio_seconds(wavs: &[PathBuf]) -> f64 {
    wavs.iter()
        .filter_map(|p| hound::WavReader::open(p).ok())
        .map(|r| r.duration() as f64 / 16_000.0)
        .sum()
}

/// The terminal event to report when the process ended without one. After
/// a cancel request any such exit is the cancel, not a failure.
pub fn missing_terminal(
    cancel_requested: bool,
    exit_ok: bool,
    stderr_tail: &[String],
) -> TrainerEvent {
    if cancel_requested {
        TrainerEvent::Error {
            code: "cancelled".into(),
            message: "cancelled".into(),
        }
    } else if exit_ok {
        TrainerEvent::Error {
            code: "internal".into(),
            message: "the trainer exited without a result".into(),
        }
    } else {
        TrainerEvent::Error {
            code: "uv_env_failed".into(),
            message: stderr_tail.join("\n"),
        }
    }
}

/// How installing an improved model went.
#[derive(Clone, Debug, PartialEq)]
pub enum InstallStep {
    /// Not better than the current model; nothing was installed.
    NotImproved,
    /// Better, but copying it into the models dir failed.
    Failed(String),
    /// Copied in; `selected` when it is now the model in use.
    Installed { model_id: String, selected: bool },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NotificationKind {
    /// "Your voice model is ready: 82 → 95"
    Ready,
    /// "Your new voice model is installed: pick it in Models"
    InstalledNotSelected,
    /// "Kept your current model: no improvement"
    Kept,
}

/// What a finished job reports: the history record's fields, the OS
/// notification and the failure notice detail, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct JobOutcome {
    pub accepted: bool,
    pub model_id: Option<String>,
    pub notification: Option<NotificationKind>,
    pub failure: Option<String>,
}

pub fn job_outcome(step: &InstallStep) -> JobOutcome {
    match step {
        InstallStep::NotImproved => JobOutcome {
            accepted: false,
            model_id: None,
            notification: Some(NotificationKind::Kept),
            failure: None,
        },
        InstallStep::Failed(e) => JobOutcome {
            accepted: false,
            model_id: None,
            notification: None,
            failure: Some(format!("install_failed: {e}")),
        },
        InstallStep::Installed { model_id, selected } => JobOutcome {
            accepted: true,
            model_id: Some(model_id.clone()),
            notification: Some(if *selected {
                NotificationKind::Ready
            } else {
                NotificationKind::InstalledNotSelected
            }),
            failure: None,
        },
    }
}

/// Samples are marked trained only when the job's result was dealt with; a
/// failed install leaves them for the next attempt.
pub fn should_mark_trained(step: &InstallStep) -> bool {
    !matches!(step, InstallStep::Failed(_))
}

/// A cancel is the user's own choice, never a failure to report.
pub fn is_failure_code(code: &str) -> bool {
    code != "cancelled"
}

/// The trainer's candidate model, only if it lies inside the job's output dir.
fn checked_candidate(candidate: &Path, output_dir: &Path) -> std::io::Result<PathBuf> {
    let candidate = candidate.canonicalize()?;
    if candidate.starts_with(output_dir.canonicalize()?) {
        Ok(candidate)
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "model file is outside the job directory",
        ))
    }
}

/// The `job.json` the trainer reads: every train and test sample.
pub fn build_job(
    job_id: &str,
    base_model: &str,
    samples: &[(VoiceSample, PathBuf)],
    current_model_path: &Path,
    output_dir: &Path,
) -> serde_json::Value {
    let split = |want: Split| -> Vec<serde_json::Value> {
        samples
            .iter()
            .filter(|(s, _)| s.split == want)
            .map(|(s, wav)| serde_json::json!({ "wav": wav, "text": s.text }))
            .collect()
    };
    serde_json::json!({
        "job_id": job_id,
        "base_model": base_model,
        "train": split(Split::Train),
        "test": split(Split::Test),
        "current_model_path": current_model_path,
        "output_dir": output_dir,
        "epochs": 5,
    })
}

/// A score for the notification: `82` or `82.5`.
pub fn format_score(score: f32) -> String {
    let rounded = (score * 10.0).round() / 10.0;
    if rounded.fract() == 0.0 {
        format!("{rounded:.0}")
    } else {
        format!("{rounded:.1}")
    }
}

// ---------------------------------------------------------------------------
// Running the trainer
// ---------------------------------------------------------------------------

impl tauri_specta::Event for TrainerEvent {
    const NAME: &'static str = "voice-trainer-event";
}

/// stderr lines kept for the `uv_env_failed` message.
const STDERR_TAIL_LINES: usize = 20;

/// How long `voice_cancel_training` waits for the trainer to stop by itself.
const CANCEL_GRACE: Duration = Duration::from_secs(10);

/// Wait before retrying to select a freshly installed model.
const SELECT_RETRY_DELAY: Duration = Duration::from_secs(2);

/// Kept model files: the one in use and the one before it.
const KEEP_MODELS: usize = 2;

/// `trainer/` next to `src-tauri/` in debug; the bundled copy in release.
/// Tauri bundles `../trainer` under `_up_/trainer` in the resource dir.
pub fn trainer_dir(app: &AppHandle) -> Result<PathBuf, String> {
    if cfg!(debug_assertions) {
        return Ok(dev_trainer_dir());
    }
    app.path()
        .resolve("_up_/trainer", BaseDirectory::Resource)
        .map_err(|e| e.to_string())
}

fn trainer_command(app: &AppHandle, uv: &Path, args: &[&OsStr]) -> Result<Command, String> {
    let dir = trainer_dir(app)?;
    let env_dir = if cfg!(debug_assertions) {
        None
    } else {
        Some(
            voice_dir(app)
                .map_err(|e| e.to_string())?
                .join("trainer-env"),
        )
    };
    let gpu = get_settings(app).trainer_use_gpu;
    Ok(uv_command(uv, &dir, env_dir.as_deref(), gpu, args))
}

/// The trainer extra that picks the torch build: CPU unless the user chose
/// their NVIDIA GPU (the CUDA build is ~2.5 GB more).
fn torch_extra(gpu: bool) -> &'static str {
    if gpu {
        "cuda"
    } else {
        "cpu"
    }
}

/// `uv run [--frozen --no-dev] --extra <cpu|cuda> --project <dir> attune-trainer <args>`.
/// With `env_dir` (the bundled, read-only project) uv.lock stays as shipped and
/// the environment goes there instead of `<dir>/.venv`.
fn uv_command(
    uv: &Path,
    dir: &Path,
    env_dir: Option<&Path>,
    gpu: bool,
    args: &[&OsStr],
) -> Command {
    let mut cmd = Command::new(uv);
    cmd.arg("run");
    if let Some(env_dir) = env_dir {
        cmd.args(["--frozen", "--no-dev"]);
        cmd.env("UV_PROJECT_ENVIRONMENT", env_dir);
    }
    cmd.args(["--extra", torch_extra(gpu)]);
    cmd.arg("--project")
        .arg(dir)
        .arg("attune-trainer")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(unix)]
    {
        // Own process group, so a kill reaches python behind uv.
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd
}

/// Whether an NVIDIA GPU with a working driver is present (`nvidia-smi -L`
/// lists one). Never true on macOS.
pub fn has_nvidia_gpu() -> bool {
    if cfg!(target_os = "macos") {
        return false;
    }
    let mut cmd = Command::new("nvidia-smi");
    cmd.arg("-L")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.output() {
        Ok(out) => out.status.success() && lists_gpu(&String::from_utf8_lossy(&out.stdout)),
        Err(_) => false,
    }
}

/// `nvidia-smi -L` prints one `GPU <n>: <name> (UUID: ...)` line per GPU.
fn lists_gpu(output: &str) -> bool {
    output.lines().any(|l| l.trim_start().starts_with("GPU "))
}

fn probe_args(train_audio_seconds: f64) -> Vec<std::ffi::OsString> {
    vec![
        "probe".into(),
        "--train-audio-seconds".into(),
        train_audio_seconds.to_string().into(),
    ]
}

#[cfg(windows)]
mod job_object {
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// A job object holding uv and everything it starts. Closing it (also when
    /// Attune itself dies) kills the whole tree.
    pub struct Job(HANDLE);

    // The handle is only passed to thread-safe Win32 calls.
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Job {
        pub fn for_child(child: &std::process::Child) -> windows::core::Result<Self> {
            use std::os::windows::io::AsRawHandle;
            unsafe {
                let job = Job(CreateJobObjectW(None, windows::core::PCWSTR::null())?);
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const core::ffi::c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )?;
                AssignProcessToJobObject(job.0, HANDLE(child.as_raw_handle()))?;
                Ok(job)
            }
        }

        pub fn terminate(&self) {
            unsafe {
                let _ = TerminateJobObject(self.0, 1);
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

/// `uv` and the trainer it runs.
struct TrainerProcess {
    child: Mutex<Child>,
    pid: u32,
    #[cfg(windows)]
    job: Option<job_object::Job>,
    exited: AtomicBool,
}

impl TrainerProcess {
    fn spawn(mut cmd: Command) -> Result<(Arc<Self>, ChildStdout, ChildStderr), String> {
        let mut child = cmd.spawn().map_err(|e| {
            log::error!("Failed to start the trainer: {e}");
            "uv_env_failed".to_string()
        })?;
        let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
            let _ = child.kill();
            return Err("internal".into());
        };
        #[cfg(windows)]
        let job = job_object::Job::for_child(&child)
            .inspect_err(|e| log::warn!("Trainer job object unavailable: {e}"))
            .ok();
        let process = Arc::new(Self {
            pid: child.id(),
            child: Mutex::new(child),
            #[cfg(windows)]
            job,
            exited: AtomicBool::new(false),
        });
        Ok((process, stdout, stderr))
    }

    /// Kills uv and the trainer behind it.
    fn kill(&self) {
        if self.exited.load(Ordering::SeqCst) {
            return;
        }
        // Negative pid: the whole process group.
        #[cfg(unix)]
        unsafe {
            libc::kill(-(self.pid as i32), libc::SIGKILL);
        }
        #[cfg(not(unix))]
        {
            #[cfg(windows)]
            {
                if let Some(job) = &self.job {
                    job.terminate();
                    return;
                }
                // No job object: kill the tree so python can't keep stdout open.
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                let killed = Command::new("taskkill")
                    .args(["/T", "/F", "/PID", &self.pid.to_string()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .creation_flags(CREATE_NO_WINDOW)
                    .status();
                if let Err(e) = killed {
                    log::warn!("taskkill failed: {e}");
                }
            }
            if let Ok(mut child) = self.child.try_lock() {
                let _ = child.kill();
            }
        }
    }
}

/// Reads protocol lines until the process ends. Returns whether it exited
/// with success and the tail of its stderr.
fn pump(
    process: &TrainerProcess,
    stdout: ChildStdout,
    stderr: ChildStderr,
    mut on_event: impl FnMut(TrainerEvent),
) -> (bool, Vec<String>) {
    let tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
    let stderr_thread = {
        let tail = Arc::clone(&tail);
        std::thread::Builder::new()
            .name("voice-trainer-stderr".into())
            .spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    log::info!("trainer: {line}");
                    if let Ok(mut tail) = tail.lock() {
                        if tail.len() == STDERR_TAIL_LINES {
                            tail.pop_front();
                        }
                        tail.push_back(line);
                    }
                }
            })
            .ok()
    };
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        match parse_line(&line) {
            Some(event) => on_event(event),
            None if !line.trim().is_empty() => log::warn!("trainer stdout: {line}"),
            None => {}
        }
    }
    if let Some(thread) = stderr_thread {
        let _ = thread.join();
    }
    let exit_ok = match process.child.lock() {
        Ok(mut child) => child.wait().map(|s| s.success()).unwrap_or(false),
        Err(_) => false,
    };
    process.exited.store(true, Ordering::SeqCst);
    let tail = tail
        .lock()
        .map(|t| t.iter().cloned().collect())
        .unwrap_or_default();
    (exit_ok, tail)
}

fn session(app: &AppHandle) -> Result<State<'_, VoiceSession>, String> {
    app.try_state::<VoiceSession>()
        .ok_or_else(|| "voice_unavailable".to_string())
}

fn train_wavs(samples: &[(VoiceSample, PathBuf)]) -> Vec<PathBuf> {
    samples
        .iter()
        .filter(|(s, _)| s.split == Split::Train)
        .map(|(_, p)| p.clone())
        .collect()
}

/// Runs `attune-trainer probe` for the samples recorded so far.
pub fn probe(app: &AppHandle) -> Result<ProbeResult, String> {
    let uv = find_uv().ok_or("uv_missing")?;
    let samples = session(app)?.samples_with_paths()?;
    let args = probe_args(audio_seconds(&train_wavs(&samples)));
    let args: Vec<&OsStr> = args.iter().map(|a| a.as_os_str()).collect();
    run_probe(trainer_command(app, &uv, &args)?, &runner(app))
}

fn run_probe(cmd: Command, runner: &TrainerRunner) -> Result<ProbeResult, String> {
    let (process, stdout, stderr) = TrainerProcess::spawn(cmd)?;
    runner.set_probe(Some(Arc::clone(&process)));
    let result = read_probe(&process, stdout, stderr);
    runner.set_probe(None);
    result
}

fn read_probe(
    process: &TrainerProcess,
    stdout: ChildStdout,
    stderr: ChildStderr,
) -> Result<ProbeResult, String> {
    let mut outcome: Option<Result<ProbeResult, String>> = None;
    let (exit_ok, tail) = pump(process, stdout, stderr, |event| match event {
        TrainerEvent::Probe(p) if outcome.is_none() => outcome = Some(Ok(p)),
        TrainerEvent::Error { code, message } if outcome.is_none() => {
            log::warn!("Trainer probe failed: {code}: {message}");
            outcome = Some(Err(code));
        }
        _ => {}
    });
    outcome.unwrap_or_else(|| match missing_terminal(false, exit_ok, &tail) {
        TrainerEvent::Error { code, message } => {
            log::warn!("Trainer probe ended without a result: {code}: {message}");
            Err(code)
        }
        _ => Err("internal".into()),
    })
}

#[derive(Clone)]
struct RunningJob {
    id: String,
    output_dir: PathBuf,
    train_ids: Arc<Vec<String>>,
    process: Arc<TrainerProcess>,
    /// Set by whoever reports the job's one terminal event.
    finished: Arc<AtomicBool>,
    /// The user asked to stop: an exit without a result is the cancel.
    cancel_requested: Arc<AtomicBool>,
}

/// The one training job that may run at a time.
#[derive(Default)]
pub struct TrainerRunner {
    current: Mutex<Option<RunningJob>>,
    /// The probe child, so quitting Attune doesn't leave it running.
    probe: Mutex<Option<Arc<TrainerProcess>>>,
}

impl TrainerRunner {
    fn current(&self) -> Option<RunningJob> {
        self.current.lock().ok().and_then(|c| c.clone())
    }

    /// Whether a training job is running.
    pub fn is_running(&self) -> bool {
        // A poisoned lock means a job thread panicked: treat as running to be safe.
        self.current.lock().map(|c| c.is_some()).unwrap_or(true)
    }

    fn clear(&self, job_id: &str) {
        if let Ok(mut current) = self.current.lock() {
            if current.as_ref().is_some_and(|j| j.id == job_id) {
                *current = None;
            }
        }
    }

    fn set_probe(&self, process: Option<Arc<TrainerProcess>>) {
        if let Ok(mut probe) = self.probe.lock() {
            *probe = process;
        }
    }

    /// Kills the running job and probe, if any. Used when Attune exits.
    pub fn kill(&self) {
        if let Some(job) = self.current() {
            job.process.kill();
        }
        if let Some(probe) = self.probe.lock().ok().and_then(|p| p.clone()) {
            probe.kill();
        }
    }
}

fn runner(app: &AppHandle) -> State<'_, TrainerRunner> {
    app.state::<TrainerRunner>()
}

/// Starts a training job in the background. Progress and the result arrive
/// as `voice-trainer-event`s.
pub fn start(app: &AppHandle, tier: &str) -> Result<(), String> {
    let base_model = base_model_for_tier(tier).ok_or("bad_tier")?;
    let runner = runner(app);
    // Held until the job is registered, so two starts can't both pass.
    let mut current = runner
        .current
        .lock()
        .map_err(|_| "voice_unavailable".to_string())?;
    if current.is_some() {
        return Err("training_running".into());
    }
    let session = session(app)?;
    if !can_train(&session.counts()?) {
        return Err("not_enough_samples".into());
    }
    let selected = get_settings(app).selected_model;
    if selected.is_empty() {
        return Err("no_model".into());
    }
    let current_model_path = app
        .state::<Arc<ModelManager>>()
        .get_model_path(&selected)
        .map_err(|_| "no_model".to_string())?;
    let uv = find_uv().ok_or("uv_missing")?;

    let samples = session.samples_with_paths()?;
    let job_id = format!("job-{}", chrono::Utc::now().timestamp_millis());
    let output_dir = voice_dir(app)
        .map_err(|e| e.to_string())?
        .join("jobs")
        .join(&job_id);
    std::fs::create_dir_all(&output_dir).map_err(|e| e.to_string())?;
    let spawned = (|| {
        let job_file = output_dir.join("job.json");
        let job = build_job(
            &job_id,
            base_model,
            &samples,
            &current_model_path,
            &output_dir,
        );
        std::fs::write(&job_file, job.to_string()).map_err(|e| e.to_string())?;
        let cmd = trainer_command(
            app,
            &uv,
            &[
                OsStr::new("train"),
                OsStr::new("--job"),
                job_file.as_os_str(),
            ],
        )?;
        TrainerProcess::spawn(cmd)
    })();
    let (process, stdout, stderr) = match spawned {
        Ok(spawned) => spawned,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&output_dir);
            return Err(e);
        }
    };
    let train_ids = samples
        .iter()
        .filter(|(s, _)| s.split == Split::Train)
        .map(|(s, _)| s.id.clone())
        .collect();
    let job = RunningJob {
        id: job_id,
        output_dir,
        train_ids: Arc::new(train_ids),
        process,
        finished: Arc::new(AtomicBool::new(false)),
        cancel_requested: Arc::new(AtomicBool::new(false)),
    };
    *current = Some(job.clone());
    drop(current);

    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("voice-trainer".into())
        .spawn({
            let job = job.clone();
            move || run_job(&app, job, stdout, stderr)
        });
    if let Err(e) = spawned {
        job.process.kill();
        runner.clear(&job.id);
        let _ = std::fs::remove_dir_all(&job.output_dir);
        return Err(e.to_string());
    }
    log::info!("Started voice training job {} ({base_model})", job.id);
    Ok(())
}

fn run_job(app: &AppHandle, job: RunningJob, stdout: ChildStdout, stderr: ChildStderr) {
    let (exit_ok, tail) = pump(&job.process, stdout, stderr, |event| match event {
        TrainerEvent::Progress { .. } => emit(app, &event),
        TrainerEvent::Done(_) | TrainerEvent::Error { .. } => finish(app, &job, event),
        TrainerEvent::Probe(_) => {}
    });
    // A no-op when a terminal event was already reported.
    finish(
        app,
        &job,
        missing_terminal(job.cancel_requested.load(Ordering::SeqCst), exit_ok, &tail),
    );
    if let Err(e) = std::fs::remove_dir_all(&job.output_dir) {
        log::warn!("Failed to remove {}: {e}", job.output_dir.display());
    }
    runner(app).clear(&job.id);
}

fn emit(app: &AppHandle, event: &TrainerEvent) {
    if let Err(e) = event.emit(app) {
        log::warn!("Failed to emit voice-trainer-event: {e}");
    }
}

/// Acts on the job's terminal event. Only the first call per job does anything.
fn finish(app: &AppHandle, job: &RunningJob, event: TrainerEvent) {
    if job.finished.swap(true, Ordering::SeqCst) {
        return;
    }
    match &event {
        TrainerEvent::Done(result) => {
            notices::clear(app, NoticeSource::Training);
            install(app, job, result);
        }
        TrainerEvent::Error { code, message } => {
            log::warn!("Voice training job {} failed: {code}: {message}", job.id);
            // A cancel is the user's own choice, not a failure.
            if is_failure_code(code) {
                notices::raise(
                    app,
                    Notice::new(NoticeCode::TrainingFailed, NoticeSource::Training)
                        .with_detail(code.clone()),
                );
                notify_failure(app);
            }
        }
        _ => {}
    }
    emit(app, &event);
}

/// Installs an improved model (or drops the candidate), records the result,
/// marks the job's samples trained and tells the user.
fn install(app: &AppHandle, job: &RunningJob, result: &TrainResult) {
    // The path comes from the trainer's output; never copy or delete a file
    // outside the job's own directory.
    let candidate = checked_candidate(Path::new(&result.gguf_path), &job.output_dir);
    let step = match &candidate {
        Err(e) => {
            log::error!(
                "Rejected the trainer's model path {}: {e}",
                result.gguf_path
            );
            InstallStep::Failed(e.to_string())
        }
        Ok(candidate) if should_accept(result.accuracy_before, result.accuracy_after) => {
            match install_model(app, candidate) {
                Ok((model_id, selected)) => InstallStep::Installed { model_id, selected },
                Err(e) => {
                    log::error!("Failed to install the voice model: {e}");
                    InstallStep::Failed(e.to_string())
                }
            }
        }
        Ok(_) => InstallStep::NotImproved,
    };
    if let Ok(candidate) = &candidate {
        let _ = std::fs::remove_file(candidate);
    }
    let outcome = job_outcome(&step);

    match voice_dir(app) {
        Ok(dir) => {
            let record = TrainingRecord {
                version: 0,
                model_id: outcome.model_id.clone(),
                base_model: result.base_model.clone(),
                accuracy_before: result.accuracy_before,
                accuracy_base: result.accuracy_base,
                accuracy_after: result.accuracy_after,
                accepted: outcome.accepted,
                created_at: chrono::Utc::now().timestamp(),
            };
            if let Err(e) = history::append(&dir, record) {
                log::error!("Failed to record the training result: {e}");
            }
        }
        Err(e) => log::error!("Voice dir unavailable: {e}"),
    }
    if should_mark_trained(&step) {
        if let Err(e) = session(app).and_then(|s| s.mark_trained(&job.train_ids)) {
            log::error!("Failed to mark samples trained: {e}");
        }
    }
    if let Some(detail) = outcome.failure {
        notices::raise(
            app,
            Notice::new(NoticeCode::TrainingFailed, NoticeSource::Training).with_detail(detail),
        );
        notify_failure(app);
    }
    if let Some(kind) = outcome.notification {
        notify(app, kind, result);
    }
}

/// Copies the candidate into the models dir, selects it the way the Models
/// page does, and prunes old voice models. Returns the new model id and
/// whether it is now the selected model.
fn install_model(app: &AppHandle, candidate: &Path) -> anyhow::Result<(String, bool)> {
    let mm = Arc::clone(&app.state::<Arc<ModelManager>>());
    let (model_id, path) = next_model_file(mm.models_dir());
    std::fs::copy(candidate, &path)?;
    mm.rescan_local_models()?;
    let selected = match switch_active_model(app, &model_id) {
        Ok(()) => true,
        Err(e) => {
            // A rescan already in progress skips ours, so the new file may
            // not be listed yet; a model load in progress also refuses.
            log::warn!("Could not select {model_id} ({e}); retrying once");
            std::thread::sleep(SELECT_RETRY_DELAY);
            mm.rescan_local_models()?;
            switch_active_model(app, &model_id)
                .inspect_err(|e| log::warn!("Installed {model_id} but could not select it: {e}"))
                .is_ok()
        }
    };
    let in_use = get_settings(app).selected_model;
    if let Err(e) = prune_models(mm.models_dir(), KEEP_MODELS, &in_use) {
        log::warn!("Failed to prune old voice models: {e}");
    }
    mm.rescan_local_models()?;
    Ok((model_id, selected))
}

fn show_notification(app: &AppHandle, body: String) {
    if let Err(e) = app
        .notification()
        .builder()
        .title(app.package_info().name.clone())
        .body(body)
        .show()
    {
        log::warn!("Failed to show the training notification: {e}");
    }
}

fn notify_failure(app: &AppHandle) {
    let strings = get_tray_translations(Some(get_settings(app).app_language));
    show_notification(app, strings.voice_training_failed);
}

fn notify(app: &AppHandle, kind: NotificationKind, result: &TrainResult) {
    let strings = get_tray_translations(Some(get_settings(app).app_language));
    let body = match kind {
        NotificationKind::Ready => strings
            .voice_model_ready
            .replace("{{before}}", &format_score(result.accuracy_before))
            .replace("{{after}}", &format_score(result.accuracy_after)),
        NotificationKind::InstalledNotSelected => strings.voice_model_installed,
        NotificationKind::Kept => strings.voice_model_kept,
    };
    show_notification(app, body);
}

/// Asks the running job to stop; kills it if it hasn't after 10 s.
pub fn cancel(app: &AppHandle) -> Result<(), String> {
    let Some(job) = runner(app).current() else {
        return Ok(());
    };
    job.cancel_requested.store(true, Ordering::SeqCst);
    std::fs::write(job.output_dir.join("CANCEL"), b"").map_err(|e| e.to_string())?;
    let app = app.clone();
    std::thread::Builder::new()
        .name("voice-trainer-cancel".into())
        .spawn(move || {
            let deadline = Instant::now() + CANCEL_GRACE;
            while Instant::now() < deadline {
                if job.process.exited.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            if job.process.exited.load(Ordering::SeqCst) {
                return;
            }
            log::warn!("Trainer ignored CANCEL for 10 s; killing it");
            // Claim the terminal event before the kill, so the job thread
            // can't report the killed process as a failure.
            finish(
                &app,
                &job,
                TrainerEvent::Error {
                    code: "cancelled".into(),
                    message: "stopped after 10 s".into(),
                },
            );
            job.process.kill();
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn parse_line_reads_each_event_kind() {
        assert_eq!(
            parse_line(
                r#"{"event":"probe","device":"cuda","vram_gb":8.0,"ram_gb":31.7,"tier":"small_en","eta_s":420,"needs_download":true}"#
            ),
            Some(TrainerEvent::Probe(ProbeResult {
                device: "cuda".into(),
                vram_gb: Some(8.0),
                ram_gb: 31.7,
                tier: "small_en".into(),
                eta_s: 420,
                needs_download: true,
            }))
        );
        assert_eq!(
            parse_line(
                r#"{"event":"probe","device":"cpu","vram_gb":null,"ram_gb":7.5,"tier":"vocab_only","eta_s":0,"needs_download":false}"#
            )
            .map(|e| matches!(e, TrainerEvent::Probe(p) if p.vram_gb.is_none())),
            Some(true)
        );
        assert_eq!(
            parse_line(
                r#"{"event":"progress","stage":"train","pct":42.5,"eta_s":120,"message":"epoch 2/5"}"#
            ),
            Some(TrainerEvent::Progress {
                stage: TrainStage::Train,
                pct: 42.5,
                eta_s: Some(120),
                message: Some("epoch 2/5".into()),
            })
        );
        assert_eq!(
            parse_line(
                r#"{"event":"progress","stage":"setup","pct":0.0,"eta_s":null,"message":null}"#
            ),
            Some(TrainerEvent::Progress {
                stage: TrainStage::Setup,
                pct: 0.0,
                eta_s: None,
                message: None,
            })
        );
        assert_eq!(
            parse_line(
                r#"{"event":"done","gguf_path":"C:\\x\\attune-voice-candidate.gguf","base_model":"openai/whisper-small.en","accuracy_before":82.0,"accuracy_base":80.1,"accuracy_after":95.0}"#
            ),
            Some(TrainerEvent::Done(TrainResult {
                gguf_path: r"C:\x\attune-voice-candidate.gguf".into(),
                base_model: "openai/whisper-small.en".into(),
                accuracy_before: 82.0,
                accuracy_base: 80.1,
                accuracy_after: 95.0,
            }))
        );
        assert_eq!(
            parse_line(r#"{"event":"error","code":"out_of_memory","message":"CUDA OOM"}"#),
            Some(TrainerEvent::Error {
                code: "out_of_memory".into(),
                message: "CUDA OOM".into(),
            })
        );
    }

    #[test]
    fn parse_line_ignores_garbage() {
        for line in [
            "",
            "   ",
            "Resolved 42 packages in 3ms",
            "{not json",
            r#"{"event":"unknown","x":1}"#,
            r#"{"no_event":true}"#,
            r#"{"event":"progress","stage":"bogus","pct":1.0,"eta_s":null,"message":null}"#,
            "[1,2,3]",
        ] {
            assert_eq!(parse_line(line), None, "{line}");
        }
        // Surrounding whitespace (e.g. a CRLF line ending) is fine.
        assert!(
            parse_line("{\"event\":\"error\",\"code\":\"internal\",\"message\":\"x\"}\r").is_some()
        );
    }

    #[test]
    fn should_accept_needs_one_point() {
        assert!(should_accept(80.0, 81.0));
        assert!(!should_accept(80.0, 80.9));
        assert!(should_accept(0.0, 95.0));
        assert!(!should_accept(90.0, 85.0));
    }

    fn touch(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"x").unwrap();
    }

    #[test]
    fn next_model_file_increments() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            next_model_file(dir.path()),
            (
                "attune-voice-v1".to_string(),
                dir.path().join("attune-voice-v1.gguf")
            )
        );
        touch(&dir.path().join("attune-voice-v1.gguf"));
        touch(&dir.path().join("attune-voice-v3.gguf"));
        touch(&dir.path().join("attune-voice-v9.gguf.partial"));
        touch(&dir.path().join("ggml-small.bin"));
        assert_eq!(
            next_model_file(dir.path()),
            (
                "attune-voice-v4".to_string(),
                dir.path().join("attune-voice-v4.gguf")
            )
        );
    }

    #[test]
    fn prune_keeps_two_and_in_use() {
        let dir = tempfile::tempdir().unwrap();
        for n in [1, 2, 3, 10] {
            touch(&dir.path().join(format!("attune-voice-v{n}.gguf")));
        }
        touch(&dir.path().join("ggml-small.bin"));
        prune_models(dir.path(), 2, "attune-voice-v1").unwrap();
        let mut left: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(
            left,
            vec![
                "attune-voice-v1.gguf",
                "attune-voice-v10.gguf",
                "attune-voice-v3.gguf",
                "ggml-small.bin"
            ]
        );
        // A model that isn't ours in use: only the two newest stay.
        prune_models(dir.path(), 2, "parakeet").unwrap();
        assert!(!dir.path().join("attune-voice-v1.gguf").exists());
        assert!(dir.path().join("attune-voice-v10.gguf").exists());
        assert!(dir.path().join("attune-voice-v3.gguf").exists());
    }

    #[test]
    fn startup_cleanup_removes_jobs_and_never_touches_models() {
        let root = tempfile::tempdir().unwrap();
        let voice = root.path().join("voice");
        let candidate = voice.join("jobs/x/attune-voice-candidate.gguf");
        let job_file = voice.join("jobs/y/job.json");
        let base_cache = voice.join("jobs/base-whisper-small.en.gguf");
        let model = root.path().join("models/attune-voice-v1.gguf");
        let profile = voice.join("profile.json");
        for p in [&candidate, &job_file, &base_cache, &model, &profile] {
            touch(p);
        }
        cleanup_stale_jobs(&voice);
        assert!(!voice.join("jobs/x").exists());
        assert!(!voice.join("jobs/y").exists());
        assert!(base_cache.exists());
        assert!(model.exists());
        assert!(profile.exists());
        // No jobs folder at all is fine.
        cleanup_stale_jobs(&root.path().join("nothing"));
    }

    #[test]
    fn missing_uv_is_reported() {
        assert_eq!(find_uv_in(&[]), None);
        let empty = tempfile::tempdir().unwrap();
        let with_uv = tempfile::tempdir().unwrap();
        let name = if cfg!(windows) { "uv.exe" } else { "uv" };
        fs::write(with_uv.path().join(name), b"").unwrap();
        assert_eq!(find_uv_in(&[empty.path().to_path_buf()]), None);
        assert_eq!(
            find_uv_in(&[empty.path().to_path_buf(), with_uv.path().to_path_buf()]),
            Some(with_uv.path().join(name))
        );
    }

    #[test]
    fn dev_trainer_dir_is_the_repo_trainer() {
        let dir = dev_trainer_dir();
        assert!(dir.join("pyproject.toml").is_file(), "{}", dir.display());
        assert!(dir.join("src/attune_trainer/cli.py").is_file());
    }

    /// Every dir under trainer/src with .py files must be bundled by the
    /// Windows map config; the loose files by both configs.
    #[test]
    fn bundle_configs_cover_the_trainer_sources() {
        fn py_dirs(dir: &Path, rel: &str, out: &mut Vec<String>) {
            let mut has_py = false;
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().to_string();
                if path.is_dir() {
                    if matches!(name.as_str(), ".venv" | "__pycache__" | "tests") {
                        continue;
                    }
                    py_dirs(&path, &format!("{rel}/{name}"), out);
                } else if name.ends_with(".py") {
                    has_py = true;
                }
            }
            if has_py {
                out.push(rel.to_string());
            }
        }

        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |name: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(root.join(name)).unwrap()).unwrap()
        };
        let windows = read("tauri.windows.conf.json");
        let map = windows["bundle"]["resources"].as_object().unwrap();

        let mut dirs = Vec::new();
        py_dirs(&root.join("../trainer/src"), "", &mut dirs);
        assert!(!dirs.is_empty());
        for rel in dirs {
            let key = format!("../trainer/src{rel}/*.py");
            let want = format!("_up_/trainer/src{rel}");
            let value = map
                .get(&key)
                .unwrap_or_else(|| panic!("tauri.windows.conf.json lacks {key}"))
                .as_str()
                .unwrap();
            assert!(value.starts_with(&want), "{key} -> {value}, want {want}");
        }

        let base = read("tauri.conf.json");
        let base_list: Vec<&str> = base["bundle"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        for file in [
            "pyproject.toml",
            "uv.lock",
            ".python-version",
            "src/attune_trainer/vendored/LICENSE",
            "src/attune_trainer/vendored/VENDORED.md",
        ] {
            let key = format!("../trainer/{file}");
            assert!(
                base_list.contains(&key.as_str()),
                "tauri.conf.json lacks {key}"
            );
            let value = map
                .get(&key)
                .unwrap_or_else(|| panic!("tauri.windows.conf.json lacks {key}"))
                .as_str()
                .unwrap();
            assert_eq!(value, format!("_up_/trainer/{file}"));
        }
    }

    #[test]
    fn tiers_map_to_base_models() {
        assert_eq!(
            base_model_for_tier("small_en"),
            Some("openai/whisper-small.en")
        );
        assert_eq!(
            base_model_for_tier("base_en"),
            Some("openai/whisper-base.en")
        );
        assert_eq!(base_model_for_tier("vocab_only"), None);
        assert_eq!(base_model_for_tier(""), None);
    }

    #[test]
    fn audio_seconds_sums_wav_lengths() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.wav");
        let b = dir.path().join("b.wav");
        crate::audio_toolkit::audio::save_wav_file(&a, &vec![0.1; 16_000 * 2]).unwrap();
        crate::audio_toolkit::audio::save_wav_file(&b, &vec![0.1; 8_000]).unwrap();
        let total = audio_seconds(&[a, b, dir.path().join("missing.wav")]);
        assert!((total - 2.5).abs() < 1e-6, "{total}");
    }

    #[test]
    fn process_without_terminal_line_maps_to_an_error() {
        let tail = vec!["error: No interpreter found".to_string(), "x".to_string()];
        assert_eq!(
            missing_terminal(false, false, &tail),
            TrainerEvent::Error {
                code: "uv_env_failed".into(),
                message: "error: No interpreter found\nx".into(),
            }
        );
        assert!(matches!(
            missing_terminal(false, true, &tail),
            TrainerEvent::Error { code, .. } if code == "internal"
        ));
    }

    fn sample(id: &str, split: Split) -> VoiceSample {
        VoiceSample {
            id: id.into(),
            sentence_id: None,
            text: format!("text {id}"),
            wav_file: format!("recordings/{id}.wav"),
            source: crate::voice::store::SampleSource::General,
            split,
            recorded_at: 0,
            trained: id == "a",
        }
    }

    #[test]
    fn job_lists_every_train_and_test_sample() {
        let samples = vec![
            (
                sample("a", Split::Train),
                PathBuf::from("/v/recordings/a.wav"),
            ),
            (
                sample("b", Split::Test),
                PathBuf::from("/v/recordings/b.wav"),
            ),
            (
                sample("c", Split::Train),
                PathBuf::from("/v/recordings/c.wav"),
            ),
        ];
        let job = build_job(
            "job-1",
            "openai/whisper-base.en",
            &samples,
            Path::new("/m/ggml-small.bin"),
            Path::new("/v/jobs/job-1"),
        );
        assert_eq!(
            job,
            serde_json::json!({
                "job_id": "job-1",
                "base_model": "openai/whisper-base.en",
                "train": [
                    {"wav": PathBuf::from("/v/recordings/a.wav"), "text": "text a"},
                    {"wav": PathBuf::from("/v/recordings/c.wav"), "text": "text c"},
                ],
                "test": [{"wav": PathBuf::from("/v/recordings/b.wav"), "text": "text b"}],
                "current_model_path": PathBuf::from("/m/ggml-small.bin"),
                "output_dir": PathBuf::from("/v/jobs/job-1"),
                "epochs": 5,
            })
        );
    }

    #[test]
    fn scores_print_without_needless_decimals() {
        assert_eq!(format_score(82.0), "82");
        assert_eq!(format_score(95.5), "95.5");
        assert_eq!(format_score(80.1), "80.1");
    }

    #[test]
    fn a_requested_cancel_is_reported_as_cancelled() {
        let tail = vec!["Traceback ...".to_string()];
        for exit_ok in [false, true] {
            assert!(matches!(
                missing_terminal(true, exit_ok, &tail),
                TrainerEvent::Error { code, .. } if code == "cancelled"
            ));
        }
    }

    #[test]
    fn job_outcome_says_ready_only_for_the_selected_model() {
        assert_eq!(
            job_outcome(&InstallStep::NotImproved),
            JobOutcome {
                accepted: false,
                model_id: None,
                notification: Some(NotificationKind::Kept),
                failure: None,
            }
        );
        assert_eq!(
            job_outcome(&InstallStep::Installed {
                model_id: "attune-voice-v2".into(),
                selected: true,
            }),
            JobOutcome {
                accepted: true,
                model_id: Some("attune-voice-v2".into()),
                notification: Some(NotificationKind::Ready),
                failure: None,
            }
        );
        assert_eq!(
            job_outcome(&InstallStep::Installed {
                model_id: "attune-voice-v2".into(),
                selected: false,
            }),
            JobOutcome {
                accepted: true,
                model_id: Some("attune-voice-v2".into()),
                notification: Some(NotificationKind::InstalledNotSelected),
                failure: None,
            }
        );
        // Better but not installed: a failure, never "no improvement".
        assert_eq!(
            job_outcome(&InstallStep::Failed("disk full".into())),
            JobOutcome {
                accepted: false,
                model_id: None,
                notification: None,
                failure: Some("install_failed: disk full".into()),
            }
        );
    }

    fn sleeper() -> Command {
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("ping");
            c.args(["-n", "30", "127.0.0.1"]);
            c
        };
        #[cfg(unix)]
        let mut cmd = {
            use std::os::unix::process::CommandExt;
            let mut c = Command::new("sleep");
            c.arg("30");
            c.process_group(0);
            c
        };
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        cmd
    }

    #[test]
    fn kill_stops_a_running_probe() {
        let runner = TrainerRunner::default();
        let (process, _stdout, _stderr) = TrainerProcess::spawn(sleeper()).unwrap();
        runner.set_probe(Some(Arc::clone(&process)));
        let started = Instant::now();
        runner.kill();
        let status = process.child.lock().unwrap().wait().unwrap();
        assert!(!status.success());
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn failed_install_does_not_mark_samples_trained() {
        assert!(!should_mark_trained(&InstallStep::Failed("disk".into())));
        assert!(should_mark_trained(&InstallStep::NotImproved));
        assert!(should_mark_trained(&InstallStep::Installed {
            model_id: "m".into(),
            selected: true,
        }));
    }

    #[test]
    fn a_cancel_is_not_a_failure() {
        assert!(!is_failure_code("cancelled"));
        assert!(is_failure_code("train_failed"));
    }

    #[test]
    fn candidate_must_be_inside_the_output_dir() {
        let out = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let inside = out.path().join("result.gguf");
        let outside = elsewhere.path().join("result.gguf");
        std::fs::write(&inside, b"x").unwrap();
        std::fs::write(&outside, b"x").unwrap();
        assert!(checked_candidate(&inside, out.path()).is_ok());
        assert!(checked_candidate(&outside, out.path()).is_err());
        // `..` can't be used to climb out of it.
        let sneaky = out
            .path()
            .join("..")
            .join(elsewhere.path().file_name().unwrap());
        assert!(checked_candidate(&sneaky.join("result.gguf"), out.path()).is_err());
        assert!(checked_candidate(&out.path().join("missing.gguf"), out.path()).is_err());
    }

    #[test]
    fn uv_is_also_looked_for_where_installers_put_it() {
        let home = Path::new("/home/me");
        assert_eq!(
            extra_uv_dirs(Some(home), false),
            vec![
                home.join(".local").join("bin"),
                home.join(".cargo").join("bin")
            ]
        );
        let mac = extra_uv_dirs(Some(home), true);
        assert!(mac.contains(&PathBuf::from("/opt/homebrew/bin")));
        assert!(mac.contains(&PathBuf::from("/usr/local/bin")));
        assert_eq!(
            extra_uv_dirs(None, true),
            vec![
                PathBuf::from("/opt/homebrew/bin"),
                PathBuf::from("/usr/local/bin")
            ]
        );
        assert!(extra_uv_dirs(None, false).is_empty());
    }

    #[test]
    fn torch_build_is_cpu_unless_gpu_chosen() {
        let args = |gpu| {
            uv_command(Path::new("uv"), Path::new("t"), None, gpu, &[])
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
        };
        assert!(args(false).windows(2).any(|w| w == ["--extra", "cpu"]));
        assert!(args(true).windows(2).any(|w| w == ["--extra", "cuda"]));
        assert!(!args(false).contains(&"cuda".to_string()));
    }

    #[test]
    fn nvidia_smi_listing_is_recognised() {
        assert!(lists_gpu(
            "GPU 0: NVIDIA GeForce RTX 3060 (UUID: GPU-1234)\n"
        ));
        assert!(!lists_gpu(""));
        assert!(!lists_gpu("No devices were found\n"));
    }

    /// Runs the real trainer once (needs uv and network on first use):
    /// `cargo test --lib voice::trainer::tests::real_probe -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_probe_returns_a_result() {
        let uv = find_uv().expect("uv on PATH");
        let args = probe_args(240.0);
        let args: Vec<&OsStr> = args.iter().map(|a| a.as_os_str()).collect();
        let started = Instant::now();
        let result = run_probe(
            uv_command(&uv, &dev_trainer_dir(), None, false, &args),
            &TrainerRunner::default(),
        );
        println!("probe after {:?}: {result:?}", started.elapsed());
        assert!(result.is_ok(), "{result:?}");
    }
}
