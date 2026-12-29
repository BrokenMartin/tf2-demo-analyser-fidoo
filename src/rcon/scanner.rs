//! Real-Time Demo Scanning & Death Detection Module
//!
//! Monitors TF2 demo recording activity in real-time, triggers demo scans on
//! player death or configurable intervals, and notifies the in-game party chat
//! via RCON when cheats are detected.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::base::cheat_analyser_base::CheatAnalyser;
use crate::lib::algorithm::{analyse_sequential_from_tick, get_algorithms, CheatAlgorithm, Demo, Detection};
use crate::lib::live_scan::{
    analysed_until, demo_recorder_id, LiveScanGate, LiveScanProgress, DEFAULT_LIVE_SCAN_INTERVAL_SECONDS,
};
use crate::lib::general_settings::GeneralSettings;
use crate::lib::parameters::{Parameter, Parameters};
use crate::util::helpers::find_default_tf2_dir;
use super::client::RconClient;
use super::vote_notifier::{VoteNotifier, VOTE_ALGORITHM};
use crate::debug_log;

/// Prints a live scanner message and writes it to the debug log (`--debug`).
macro_rules! live_log {
    ($($arg:tt)*) => {{
        let line = format!($($arg)*);
        println!("{line}");
        debug_log!("{line}");
    }};
}

/// Like `live_log!`, on stderr.
macro_rules! live_elog {
    ($($arg:tt)*) => {{
        let line = format!($($arg)*);
        eprintln!("{line}");
        debug_log!("{line}");
    }};
}

#[derive(Debug, Clone)]
pub struct RealTimeScanConfig {
    pub port: i32,
    pub password: String,
    pub scan_on_death: bool,
    /// With `scan_on_death`, also scan every `scan_interval_seconds`; whichever comes first.
    pub scan_periodic_too: bool,
    pub scan_interval_seconds: u64,
    pub party_chat_alerts: bool,
    pub warn_marked_cheaters: bool,
    /// Announce each votekick (caller, target, yes/no voters) in party chat once it has finished.
    pub vote_notifications: bool,
    /// Skip the notifications about the recorder (detections, marked cheater and playerlist warnings).
    pub ignore_recorder: bool,
}

impl Default for RealTimeScanConfig {
    fn default() -> Self {
        Self {
            port: 27015,
            password: String::new(),
            scan_on_death: true,
            scan_periodic_too: false,
            scan_interval_seconds: DEFAULT_LIVE_SCAN_INTERVAL_SECONDS,
            party_chat_alerts: true,
            warn_marked_cheaters: true,
            vote_notifications: false,
            ignore_recorder: true,
        }
    }
}

/// How often the `status` command is issued to look for marked cheaters on the server.
const STATUS_POLL_INTERVAL: Duration = Duration::from_secs(20);
/// How long to wait for the server's `status` reply to show up in `console.log`.
const STATUS_REPLY_DELAY: Duration = Duration::from_millis(900);
const STEAM_ID64_BASE: u64 = 76561197960265728;

/// SteamID64 of the account logged in to Steam, which is the one recording the live demo
/// (`HKCU\Software\Valve\Steam\ActiveProcess\ActiveUser`, 0 while logged out).
#[cfg(windows)]
pub fn local_steam_id() -> Option<u64> {
    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            hkey: isize,
            sub_key: *const u16,
            value: *const u16,
            flags: u32,
            value_type: *mut u32,
            data: *mut std::ffi::c_void,
            data_len: *mut u32,
        ) -> i32;
    }
    const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as i32 as isize;
    const RRF_RT_REG_DWORD: u32 = 0x18;
    let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (sub_key, value) = (wide(r"Software\Valve\Steam\ActiveProcess"), wide("ActiveUser"));
    let mut account = 0u32;
    let mut len = std::mem::size_of::<u32>() as u32;
    // SAFETY: both strings are NUL-terminated and `account` holds the requested DWORD.
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            sub_key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&mut account as *mut u32).cast(),
            &mut len,
        )
    };
    (status == 0 && account != 0).then(|| STEAM_ID64_BASE + u64::from(account))
}

#[cfg(not(windows))]
pub fn local_steam_id() -> Option<u64> {
    None
}

/// Parses the player rows of a `status` output into `(steam_id64, name)` pairs.
/// Rows look like: `#    123 "Some Name"   [U:1:12345678]   12:34   50  0 active`.
/// Bots (`BOT` unique id) and the header row are skipped.
pub fn parse_status_players(text: &str) -> Vec<(u64, String)> {
    let mut players = Vec::new();
    for line in text.lines() {
        let clean = strip_console_timestamp(line);
        if !clean.starts_with('#') {
            continue;
        }
        let (Some(name_start), Some(name_end)) = (clean.find('"'), clean.rfind('"')) else {
            continue;
        };
        if name_end <= name_start {
            continue;
        }
        let name = &clean[name_start + 1..name_end];
        let Some(uniqueid) = clean[name_end + 1..].split_whitespace().next() else {
            continue;
        };
        let Some(account) = uniqueid
            .strip_prefix("[U:1:")
            .and_then(|s| s.strip_suffix(']'))
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        players.push((STEAM_ID64_BASE + account, name.to_string()));
    }
    players
}

/// Reads raw bytes from `path` starting at `start`, up to `max_bytes` (or EOF if `None`), in shared read mode.
fn read_log_bytes(path: &Path, start: u64, max_bytes: Option<u64>) -> Option<Vec<u8>> {
    let mut file = open_recording_file(path).ok()?;
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    match max_bytes {
        Some(limit) => {
            file.take(limit).read_to_end(&mut buf).ok()?;
        }
        None => {
            file.read_to_end(&mut buf).ok()?;
        }
    }
    Some(buf)
}

/// Reads the bytes appended to `console.log` since `from_pos` (shared read mode).
fn read_log_since(path: &Path, from_pos: u64) -> Option<String> {
    let mut file = open_recording_file(path).ok()?;
    let len = file.metadata().ok()?.len();
    let start = if len < from_pos { 0 } else { from_pos };
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

pub enum RealTimeScanEvent {
    DemoDetected {
        demo_path: PathBuf,
        recorder_name: Option<String>,
    },
    DeathDetected {
        victim: String,
    },
    /// The active demo was closed (or went stale); it is no longer scanned.
    RecordingStopped(PathBuf),
    ScanStarted(PathBuf),
    ScanFinished {
        demo_path: PathBuf,
        analyser: CheatAnalyser<'static>,
        new_notifications: Vec<(String, String, u32)>, // (player_name, algorithm, tick)
        alerts_sent: bool,
        /// `LiveScanGate::epoch` when the scan started: the results are outdated by a manual rescan
        /// that finished after that.
        epoch: u64,
        revision: u64,
    },
    RconStatus(String),
    RconConnected(bool),
    /// Queued party chat alerts delivered later (e.g. after RCON reconnected or a manual rescan).
    PartyAlertsSent(usize),
    /// Marked cheaters found on the current server and announced in party chat.
    MarkedCheatersOnServer(Vec<String>),
}

/// Resolves the TF2 game directory (`tf`).
pub fn find_tf2_root_dir() -> Option<PathBuf> {
    if let Some(demos_dir) = find_default_tf2_dir() {
        if demos_dir
            .file_name()
            .map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case("demos"))
        {
            if let Some(parent) = demos_dir.parent() {
                return Some(parent.to_path_buf());
            }
        }
        Some(demos_dir)
    } else {
        None
    }
}

/// Compares two demo paths, treating path separators and ASCII casing as equivalent on Windows.
fn same_demo_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    #[cfg(windows)]
    {
        let strip = |p: &Path| {
            let s = p.to_string_lossy();
            let trimmed = s.strip_prefix(r"\\?\").unwrap_or(&s);
            PathBuf::from(trimmed)
        };
        let pa = strip(a);
        let pb = strip(b);
        let mut ca = pa.components();
        let mut cb = pb.components();
        loop {
            match (ca.next(), cb.next()) {
                (None, None) => return true,
                (Some(x), Some(y)) => {
                    if !x
                        .as_os_str()
                        .to_string_lossy()
                        .eq_ignore_ascii_case(&y.as_os_str().to_string_lossy())
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Number of newest `.dem` files per directory always re-checked with live `path.metadata()`
/// even if their directory-entry timestamp looks older than the trace window, because Windows NTFS
/// `FindNextFileW` can cache stale size (`0`) and stale mtime for an open write handle.
const FALLBACK_ALWAYS_STAT_NEWEST: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DemoHeaderState {
    /// Valid `HL2DEMO\0` header with zero playback ticks and frames (actively recording or crashed).
    Active,
    /// Valid `HL2DEMO\0` header with non-zero playback ticks or frames (recording finished).
    Finished,
    /// Fewer than 1072 bytes or non-matching magic.
    IncompleteOrInvalid,
    /// Could not be opened in shared mode.
    Unreadable,
}

fn inspect_demo_header(path: &Path) -> DemoHeaderState {
    let Ok(mut file) = open_recording_file(path) else {
        return DemoHeaderState::Unreadable;
    };
    let mut header = [0u8; 1072];
    if file.read_exact(&mut header).is_err() || &header[0..8] != b"HL2DEMO\0" {
        return DemoHeaderState::IncompleteOrInvalid;
    }
    // playback_time f32 at 1056, playback_ticks i32 at 1060, playback_frames i32 at 1064
    let ticks = i32::from_le_bytes(header[1060..1064].try_into().unwrap());
    let frames = i32::from_le_bytes(header[1064..1068].try_into().unwrap());
    if ticks > 0 || frames > 0 {
        DemoHeaderState::Finished
    } else {
        DemoHeaderState::Active
    }
}

fn is_demo_actively_recording(path: &Path) -> bool {
    matches!(inspect_demo_header(path), DemoHeaderState::Active)
}

fn is_dem_filename(name: &std::ffi::OsStr) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dem"))
}

fn demo_search_dirs_from_tf_dir(tf_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let demos_sub = tf_dir.join("demos");
    if demos_sub.is_dir() {
        dirs.push(demos_sub);
    }
    dirs.push(tf_dir.to_path_buf());
    dirs
}

/// Searches the standard TF2 demo directories for a `.dem` file actively being recorded.
/// A file is considered "actively being recorded" if it:
/// 1. Has at least 1072 bytes (valid header size)
/// 2. Starts with `HL2DEMO\0`
/// 3. Was modified within the last 60 seconds
/// 4. Has not been finished (see `is_demo_recording_finished`)
pub fn find_recording_demo() -> Option<PathBuf> {
    let search_dirs = find_tf2_root_dir()
        .map(|d| demo_search_dirs_from_tf_dir(&d))
        .unwrap_or_default();
    find_recording_demo_in_dirs(&search_dirs, None)
}

/// `find_recording_demo`, reporting the folders searched and why recent demos were skipped.
pub fn find_recording_demo_traced(trace: &mut dyn FnMut(String)) -> Option<PathBuf> {
    let search_dirs = find_tf2_root_dir()
        .map(|d| demo_search_dirs_from_tf_dir(&d))
        .unwrap_or_default();
    find_recording_demo_in_dirs(&search_dirs, Some(trace))
}

fn find_recording_demo_in_dirs(
    search_dirs: &[PathBuf],
    mut trace: Option<&mut dyn FnMut(String)>,
) -> Option<PathBuf> {
    let mut newest_candidate: Option<(PathBuf, std::time::SystemTime)> = None;

    if search_dirs.is_empty() {
        if let Some(t) = trace.as_deref_mut() {
            t("Recording search: TF2 folder not found".to_string());
        }
        return None;
    }

    for dir in search_dirs {
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(e) => {
                if let Some(t) = trace.as_deref_mut() {
                    t(format!("Recording search: cannot list {}: {e}", dir.display()));
                }
                continue;
            }
        };
        if let Some(t) = trace.as_deref_mut() {
            t(format!("Recording search: looking in {}", dir.display()));
        }

        // Pass 1: filter using directory-entry metadata (`FindNextFileW` on Windows, avoiding
        // per-file disk seeks/opens across thousands of historical demos on an HDD).
        // Because Windows NTFS may report stale `len == 0` / stale `modified` in directory
        // enumeration for a file whose write handle is still open, we keep:
        // - any `.dem` whose directory-entry modified/created time is within the last 10 minutes,
        // - any recent (24h) zero-byte `.dem` entry (typical of an open NTFS handle),
        // - plus the `FALLBACK_ALWAYS_STAT_NEWEST` newest remaining `.dem` entries.
        let mut candidates: Vec<PathBuf> = Vec::new();
        let mut newest_others: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();

        for entry in entries.flatten() {
            if !is_dem_filename(&entry.file_name()) {
                continue;
            }
            let Ok(dir_meta) = entry.metadata() else {
                continue;
            };
            if !dir_meta.is_file() {
                continue;
            }

            let dir_mod = dir_meta.modified().ok();
            let dir_created = dir_meta.created().ok();
            let dir_time = match (dir_mod, dir_created) {
                (Some(m), Some(c)) => Some(m.max(c)),
                (Some(m), None) => Some(m),
                (None, Some(c)) => Some(c),
                (None, None) => None,
            };
            let dir_elapsed_secs = dir_time
                .and_then(|t| t.elapsed().ok())
                .map(|e| e.as_secs());

            let recent_in_dir = dir_elapsed_secs.is_some_and(|s| s <= 600);
            let open_zero_len = dir_meta.len() == 0 && dir_elapsed_secs.map_or(true, |s| s <= 86_400);
            if recent_in_dir || open_zero_len {
                candidates.push(entry.path());
            } else if let Some(t) = dir_time {
                if newest_others.len() < FALLBACK_ALWAYS_STAT_NEWEST {
                    newest_others.push((t, entry.path()));
                } else if let Some((min_idx, (min_t, _))) = newest_others
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (ts, _))| *ts)
                {
                    if t > *min_t {
                        newest_others[min_idx] = (t, entry.path());
                    }
                }
            }
        }
        candidates.extend(newest_others.into_iter().map(|(_, p)| p));

        // Pass 2: query live file metadata (`GetFileAttributesExW` on Windows) only for the small
        // candidate set, and open/read the 1072-byte header ONCE only for files modified recently.
        for path in candidates {
            let Ok(meta) = path.metadata() else {
                continue;
            };
            let modified = meta.modified().ok();
            let elapsed_secs = modified.and_then(|m| m.elapsed().ok()).map(|e| e.as_secs());
            let is_recording_window = meta.len() >= 1072 && elapsed_secs.is_some_and(|s| s <= 60);
            let should_trace = trace.is_some() && elapsed_secs.is_some_and(|s| s <= 600);

            if !is_recording_window && !should_trace {
                continue;
            }

            let state = inspect_demo_header(&path);
            if let Some(t) = trace.as_deref_mut() {
                if should_trace {
                    let state_str = match state {
                        DemoHeaderState::Active => "active (OK)",
                        DemoHeaderState::Finished => "finished (OK)",
                        DemoHeaderState::IncompleteOrInvalid => "incomplete/invalid header (OK)",
                        DemoHeaderState::Unreadable => "shared open FAILED",
                    };
                    t(format!(
                        "  {}: {} bytes, modified {}s ago, state={state_str}",
                        path.display(),
                        meta.len(),
                        elapsed_secs.unwrap_or(0),
                    ));
                }
            }

            if is_recording_window && state == DemoHeaderState::Active {
                if let Some(modified) = modified {
                    match &newest_candidate {
                        Some((_, prev_mod)) if modified > *prev_mod => {
                            newest_candidate = Some((path, modified));
                        }
                        None => {
                            newest_candidate = Some((path, modified));
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    newest_candidate.map(|(p, _)| p)
}

/// Whether TF2 has stopped recording the demo. The engine writes the header with zero playback
/// time, ticks and frames when the recording starts and fills them in (and appends the stop
/// frame) only when it stops, so they stay zero while it is being recorded (and after a crash).
pub fn is_demo_recording_finished(path: &Path) -> bool {
    matches!(inspect_demo_header(path), DemoHeaderState::Finished)
}

/// Reads the player (recorder) nickname stored inside the demo header.
pub fn get_demo_recorder_name(path: &Path) -> Option<String> {
    let mut file = open_recording_file(path).ok()?;
    let mut header = [0u8; 1072];
    file.read_exact(&mut header).ok()?;
    if &header[0..8] != b"HL2DEMO\0" {
        return None;
    }
    // client_name is at byte offset 276..536 (260 bytes)
    let client_name_slice = &header[276..536];
    let end = client_name_slice.iter().position(|&b| b == 0).unwrap_or(260);
    let name = String::from_utf8_lossy(&client_name_slice[..end])
        .trim()
        .to_string();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

/// Opens a file in shared read mode so TF2's active write lock does not fail on Windows.
pub fn open_recording_file(path: &Path) -> std::io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_SHARE_READ (1) | FILE_SHARE_WRITE (2) | FILE_SHARE_DELETE (4) = 7
        std::fs::OpenOptions::new()
            .read(true)
            .share_mode(7)
            .open(path)
    }
    #[cfg(not(windows))]
    {
        std::fs::File::open(path)
    }
}

/// Reads all available bytes from a recording demo file with shared read permissions.
pub fn read_recording_demo_bytes(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut file = open_recording_file(path)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Caches the resolved TF2 root directory (`tf`) so the 600 ms scanner loop does not re-read the
/// Windows registry, `libraryfolders.vdf`, and secondary drives several times per second.
struct CachedTf2Dir {
    tf_dir: Option<PathBuf>,
    last_refresh: Instant,
    override_gen: u64,
}

impl CachedTf2Dir {
    const REFRESH_INTERVAL: Duration = Duration::from_secs(10);

    fn new() -> Self {
        Self {
            tf_dir: None,
            last_refresh: Instant::now() - Self::REFRESH_INTERVAL,
            override_gen: crate::util::helpers::tf2_dir_override_generation(),
        }
    }

    fn get(&mut self) -> Option<PathBuf> {
        let gen = crate::util::helpers::tf2_dir_override_generation();
        let needs_refresh = gen != self.override_gen
            || self.last_refresh.elapsed() >= Self::REFRESH_INTERVAL
            || self.tf_dir.as_ref().is_none_or(|d| !d.is_dir());
        if needs_refresh {
            self.override_gen = gen;
            self.last_refresh = Instant::now();
            self.tf_dir = find_tf2_root_dir();
        }
        self.tf_dir.clone()
    }
}

/// Follows `console.log` to know which demo TF2 is recording: demo support (and `record`) prints
/// `Recording to demos\<name>.dem...` when a recording starts and `Completed demo, ...` when it ends.
/// Unlike the demo file's modification time this is correct right away, also when the recording
/// has been running for a long time before the scanner was turned on.
#[derive(Default)]
struct ConsoleDemoTracker {
    /// Raw byte offset in `console.log` up to which complete lines were processed (None: not read yet)
    pos: Option<u64>,
    /// Demo the console says is being recorded (path as printed by the game)
    recording: Option<String>,
}

impl ConsoleDemoTracker {
    /// Largest part of the log looked through when the scanner starts.
    const MAX_INITIAL_WINDOW: u64 = 64 * 1024 * 1024;
    /// Initial chunk size when walking backwards from EOF.
    const INITIAL_CHUNK: u64 = 1024 * 1024;
    /// Maximum single chunk read during backward scan.
    const MAX_CHUNK: u64 = 8 * 1024 * 1024;

    /// Processes what was added to the log since the last call; returns the demo that is being
    /// recorded, if the file exists, is a demo and has not been finished.
    fn poll(&mut self, tf_dir: &Path) -> Option<PathBuf> {
        let log_path = tf_dir.join("console.log");
        let len = std::fs::metadata(&log_path).ok()?.len();
        match self.pos {
            Some(pos) if len >= pos => {
                if len > pos {
                    if let Some(buf) = read_log_bytes(&log_path, pos, None) {
                        // Compute line boundaries on RAW bytes so invalid UTF-8 sequences
                        // (which `from_utf8_lossy` expands to 3-byte U+FFFD) never push `pos`
                        // past EOF and trigger repeated full tail re-reads.
                        let complete = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
                        if complete > 0 {
                            let text = String::from_utf8_lossy(&buf[..complete]);
                            self.process(&text);
                            self.pos = Some(pos + complete as u64);
                        }
                    }
                }
            }
            _ => {
                // First read (or the log was truncated/replaced): walk backward in non-overlapping
                // chunks from EOF until a recording event shows up or `MAX_INITIAL_WINDOW` is reached.
                let started = Instant::now();
                self.recording = None;
                let floor = len.saturating_sub(Self::MAX_INITIAL_WINDOW);
                let mut chunk_end = len;
                let mut chunk_size = Self::INITIAL_CHUNK;
                let mut tail_complete_pos: Option<u64> = None;
                let mut total_bytes_read: u64 = 0;

                while chunk_end > floor {
                    let chunk_start = chunk_end.saturating_sub(chunk_size).max(floor);
                    let to_read = chunk_end - chunk_start;
                    let Some(buf) = read_log_bytes(&log_path, chunk_start, Some(to_read)) else {
                        break;
                    };
                    total_bytes_read += buf.len() as u64;

                    let begin = if chunk_start > 0 {
                        buf.iter().position(|&b| b == b'\n').map_or(buf.len(), |i| i + 1)
                    } else {
                        0
                    };
                    let complete = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
                    if tail_complete_pos.is_none() {
                        // Track exact raw byte offset of the last complete newline at EOF.
                        tail_complete_pos = Some(chunk_start + complete as u64);
                    }

                    let slice_end = complete.max(begin);
                    let found = if slice_end > begin {
                        let text = String::from_utf8_lossy(&buf[begin..slice_end]);
                        self.process(&text)
                    } else {
                        false
                    };
                    if found || chunk_start == floor {
                        break;
                    }
                    // Overlap only the single cut line at `chunk_start..chunk_start+begin` so a
                    // recording event straddling a chunk boundary is never missed.
                    let next_end = chunk_start + begin as u64;
                    if next_end >= chunk_end {
                        // A single line longer than `chunk_size` had no newline at all; step back cleanly.
                        chunk_end = chunk_start;
                    } else {
                        chunk_end = next_end;
                    }
                    chunk_size = (chunk_size * 2).min(Self::MAX_CHUNK);
                }

                // If the log was empty or contained no newline at all in the scanned window, start at `len`
                // only when nothing readable remained, or at `0` for a tiny partial first line.
                let new_pos = tail_complete_pos.unwrap_or(0).min(len);
                self.pos = Some(new_pos);
                if started.elapsed() >= Duration::from_millis(100) {
                    debug_log!(
                        "[Live Scanner] Initial console.log scan read {} KB in {} ms (recording={:?})",
                        total_bytes_read / 1024,
                        started.elapsed().as_millis(),
                        self.recording
                    );
                }
            }
        }
        let name = self.recording.as_deref()?;
        let path = tf_dir.join(name);
        is_demo_actively_recording(&path).then_some(path)
    }

    /// Returns whether a recording event was seen.
    fn process(&mut self, text: &str) -> bool {
        let mut found = false;
        for line in text.lines() {
            let line = strip_console_timestamp(line);
            if let Some(rest) = line.strip_prefix("Recording to ") {
                if let Some(name) = rest.trim_end().strip_suffix("...") {
                    if name.to_ascii_lowercase().ends_with(".dem") {
                        self.recording = Some(name.trim().to_string());
                        found = true;
                    }
                }
            } else if line.starts_with("Completed demo,") {
                self.recording = None;
                found = true;
            }
        }
        found
    }
}

/// Strips optional console timestamps (e.g. `10/12/2026 - 01:55:17: `) from log lines.
pub fn strip_console_timestamp(line: &str) -> &str {
    let trimmed = line.trim();
    // Checked on bytes: lines can contain multi-byte characters (player names, chat), and slicing
    // the str at a byte index inside one of them panics.
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 23
        && bytes[21] == b':'
        && bytes[22] == b' '
        && bytes[..10].contains(&b'/')
        && bytes[..20].contains(&b'-')
    {
        // Byte 22 is an ASCII space, so byte 23 is always a char boundary
        trimmed[23..].trim()
    } else {
        trimmed
    }
}

/// Parses the victim player name from kill or suicide messages in `console.log`.
/// Examples:
/// - `"Kim Shii killed LESNUK with sniperrifle."` -> `Some("LESNUK")`
/// - `"Shotgun killed ChuvachokGB with rocketlauncher_directhit. (crit)"` -> `Some("ChuvachokGB")`
/// - `"Kim Shii suicided."` -> `Some("Kim Shii")`
/// - `"Kim Shii died."` -> `Some("Kim Shii")`
pub fn parse_death_victim(clean_line: &str) -> Option<&str> {
    let s = clean_line.trim();
    if let Some(killed_idx) = s.find(" killed ") {
        let after_killed = &s[killed_idx + 8..];
        if let Some(with_idx) = after_killed.rfind(" with ") {
            let victim = after_killed[..with_idx].trim();
            if !victim.is_empty() {
                return Some(victim);
            }
        }
    }
    if let Some(suicided) = s.strip_suffix(" suicided.") {
        let victim = suicided.trim();
        if !victim.is_empty() {
            return Some(victim);
        }
    }
    if let Some(died) = s.strip_suffix(" died.") {
        let victim = died.trim();
        if !victim.is_empty() {
            return Some(victim);
        }
    }
    None
}

/// Tracks TF2 `console.log` from the current file end to detect player death events.
pub struct DeathTracker {
    console_log_path: PathBuf,
    last_seek_pos: u64,
}

impl DeathTracker {
    pub fn new(console_log_path: PathBuf) -> Self {
        let current_len = std::fs::metadata(&console_log_path)
            .map(|m| m.len())
            .unwrap_or(0);
        Self {
            console_log_path,
            last_seek_pos: current_len,
        }
    }

    pub fn reset_to_end(&mut self) {
        if let Ok(meta) = std::fs::metadata(&self.console_log_path) {
            self.last_seek_pos = meta.len();
        }
    }

    /// Reads newly appended lines and returns `true` if `recorder_name` died.
    pub fn check_death(&mut self, recorder_name: &str) -> bool {
        let mut file = match open_recording_file(&self.console_log_path) {
            Ok(f) => f,
            Err(_) => return false,
        };

        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if file_len < self.last_seek_pos {
            // Log file was truncated/cleared
            self.last_seek_pos = 0;
        }
        if file_len == self.last_seek_pos {
            return false;
        }

        if file.seek(SeekFrom::Start(self.last_seek_pos)).is_err() {
            return false;
        }

        let mut buf = Vec::new();
        if file.read_to_end(&mut buf).is_err() {
            return false;
        }

        let complete = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        if complete == 0 {
            return false;
        }
        self.last_seek_pos += complete as u64;

        let text = String::from_utf8_lossy(&buf[..complete]);
        let mut died = false;

        for line in text.lines() {
            let clean = strip_console_timestamp(line);
            if let Some(victim) = parse_death_victim(clean) {
                let v = victim.trim().trim_matches('"');
                let r = recorder_name.trim().trim_matches('"');
                if v.eq_ignore_ascii_case(r) || v == r {
                    died = true;
                    break;
                }
            }
        }

        died
    }
}

/// Builds algorithm instances based on the GUI selection and parameter overrides, without the
/// algorithms live scans skip.
pub fn build_configured_algorithms(
    algos_map: &std::collections::HashMap<String, bool>,
    params_map: &std::collections::HashMap<String, Parameters>,
) -> Vec<Box<dyn CheatAlgorithm<'static> + Send>> {
    let mut algorithms = Vec::new();
    for mut algo in get_algorithms() {
        let name = algo.algorithm_name().to_string();
        let enabled = algos_map.get(&name).copied().unwrap_or_else(|| algo.default_enabled());
        if !enabled || algo.skipped_in_live_scan() {
            continue;
        }
        if let Some(algo_params) = algo.params() {
            if let Some(p) = params_map.get(&name) {
                algo_params.clone_from(p);
            }
        }
        algorithms.push(algo);
    }
    algorithms
}

/// Makes sure the vote algorithm runs in the scan, even if the user has not enabled it.
pub fn ensure_vote_algorithm(algorithms: &mut Vec<Box<dyn CheatAlgorithm<'static> + Send>>) {
    if !algorithms.iter().any(|a| a.algorithm_name() == VOTE_ALGORITHM) {
        match get_algorithms().into_iter().find(|a| a.algorithm_name() == VOTE_ALGORITHM) {
            Some(algo) => algorithms.push(algo),
            None => {
                live_log!("[Live Scanner] {VOTE_ALGORITHM} is not part of this build — no vote notifications");
                return;
            }
        }
    }
    if let Some(params) = algorithms
        .iter_mut()
        .find(|a| a.algorithm_name() == VOTE_ALGORITHM)
        .and_then(|a| a.params())
    {
        params.insert("enabled".to_string(), Parameter::Bool(true));
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingPartyAlert {
    player: u64,
    player_name: String,
    algorithm: String,
}

/// Tracks cheat detections already reported to the UI (`seen`), already delivered to party chat
/// (`notified`), and waiting for RCON delivery (`pending`).
///
/// Keeping `seen` and `notified` separate ensures detections found while RCON is disconnected
/// (or whose `say_party` command fails) are not permanently dropped: they remain in `pending`
/// and are flushed as soon as RCON is connected again.
#[derive(Default)]
struct PartyAlertQueue {
    seen: HashSet<(u64, String)>,
    notified: HashSet<(u64, String)>,
    pending: VecDeque<PendingPartyAlert>,
}

impl PartyAlertQueue {
    fn clear(&mut self) {
        self.seen.clear();
        self.notified.clear();
        self.pending.clear();
    }

    fn clear_pending(&mut self) {
        self.pending.clear();
    }

    fn drop_ignored(&mut self, ignored_recorder: Option<u64>) {
        if let Some(ignored) = ignored_recorder {
            self.pending.retain(|a| a.player != ignored);
        }
    }

    fn pending_len(&self) -> usize {
        self.pending.len()
    }

    fn sync_detections(
        &mut self,
        detections: &[Detection],
        player_name_of: impl Fn(u64) -> String,
        ignored_recorder: Option<u64>,
        party_chat_alerts: bool,
    ) -> Vec<(String, String, u32)> {
        let mut new_notifications = Vec::new();
        let mut active_keys: HashSet<(u64, String)> = HashSet::new();
        let mut names: HashMap<u64, String> = HashMap::new();
        let mut active_order: Vec<(u64, String, String)> = Vec::new();

        for det in detections
            .iter()
            .filter(|d| d.algorithm != VOTE_ALGORITHM && ignored_recorder != Some(d.player))
        {
            let key = (det.player, det.algorithm.clone());
            let player_name = names
                .entry(det.player)
                .or_insert_with(|| player_name_of(det.player))
                .clone();

            if self.seen.insert(key.clone()) {
                new_notifications.push((player_name.clone(), det.algorithm.clone(), det.tick));
            }
            if active_keys.insert(key) {
                active_order.push((det.player, player_name, det.algorithm.clone()));
            }
        }

        if !party_chat_alerts {
            // Do not mark active detections as notified while alerts are disabled so enabling the
            // setting later can still announce them.
            self.pending.clear();
            return new_notifications;
        }

        // Prune retracted provisional detections / newly ignored recorder and refresh player names
        self.pending.retain_mut(|alert| {
            let key = (alert.player, alert.algorithm.clone());
            if !active_keys.contains(&key) || self.notified.contains(&key) {
                return false;
            }
            if let Some(name) = names.get(&alert.player) {
                alert.player_name.clone_from(name);
            }
            true
        });

        let mut queued_keys: HashSet<(u64, String)> = self
            .pending
            .iter()
            .map(|a| (a.player, a.algorithm.clone()))
            .collect();

        for (player, player_name, algorithm) in active_order {
            let key = (player, algorithm.clone());
            if !self.notified.contains(&key) && queued_keys.insert(key) {
                self.pending.push_back(PendingPartyAlert {
                    player,
                    player_name,
                    algorithm,
                });
            }
        }

        new_notifications
    }

    fn flush_with(
        &mut self,
        ignored_recorder: Option<u64>,
        mut send: impl FnMut(&str) -> Result<(), String>,
        mut on_sent: impl FnMut(&str),
        mut on_err: impl FnMut(&str),
        mut space: impl FnMut(),
    ) -> usize {
        let mut sent = 0usize;
        while let Some(front) = self.pending.front() {
            if ignored_recorder == Some(front.player)
                || self.notified.contains(&(front.player, front.algorithm.clone()))
            {
                self.pending.pop_front();
                continue;
            }
            let alert = format!("[Analyser] {} flagged for {}", front.player_name, front.algorithm);
            match send(&alert) {
                Ok(()) => {
                    let item = self.pending.pop_front().unwrap();
                    self.notified.insert((item.player, item.algorithm));
                    on_sent(&alert);
                    sent += 1;
                    if !self.pending.is_empty() {
                        space();
                    }
                }
                Err(e) => {
                    on_err(&e);
                    break;
                }
            }
        }
        sent
    }

    fn flush_rcon(&mut self, rcon_client: &mut RconClient, ignored_recorder: Option<u64>) -> usize {
        if !rcon_client.is_connected() {
            return 0;
        }
        self.flush_with(
            ignored_recorder,
            |msg| rcon_client.send_party_chat(msg).map(|_| ()),
            |msg| live_log!("[Live Scanner] Party alert sent: {msg}"),
            |e| debug_log!("[Live Scanner] Party chat send failed (will retry on reconnect): {e}"),
            || std::thread::sleep(Duration::from_millis(300)),
        )
    }
}

fn flush_party_lines_with(
    pending_lines: &mut VecDeque<String>,
    mut send: impl FnMut(&str) -> Result<(), String>,
    mut on_sent: impl FnMut(&str),
    mut on_err: impl FnMut(&str),
    mut space: impl FnMut(),
) -> usize {
    let mut sent = 0usize;
    while let Some(line) = pending_lines.front() {
        match send(line) {
            Ok(()) => {
                let sent_line = pending_lines.pop_front().unwrap();
                on_sent(&sent_line);
                sent += 1;
                if !pending_lines.is_empty() {
                    space();
                }
            }
            Err(e) => {
                on_err(&e);
                break;
            }
        }
    }
    sent
}

/// Sends queued lines to the party chat, spaced out so the game does not drop any.
/// Stops on the first RCON failure so remaining lines stay queued for retry after reconnect.
fn flush_party_lines(rcon_client: &mut RconClient, pending_lines: &mut VecDeque<String>) -> usize {
    if !rcon_client.is_connected() {
        return 0;
    }
    flush_party_lines_with(
        pending_lines,
        |line| rcon_client.send_party_chat(line).map(|_| ()),
        |line| live_log!("[Live Scanner] Party alert sent: {line}"),
        |e| debug_log!("[Live Scanner] Party chat send failed (will retry on reconnect): {e}"),
        || std::thread::sleep(Duration::from_millis(300)),
    )
}

fn sync_rcon_connected_event(
    tx: &std::sync::mpsc::Sender<RealTimeScanEvent>,
    rcon_client: &RconClient,
    prev_rcon_connected: &mut Option<bool>,
) -> bool {
    let connected = rcon_client.is_connected();
    if *prev_rcon_connected != Some(connected) {
        *prev_rcon_connected = Some(connected);
        let _ = tx.send(RealTimeScanEvent::RconConnected(connected));
    }
    connected
}

/// `--debug`: checks that RCON commands really run in TF2 by echoing a unique line into its console,
/// then looks for the line in the RCON reply and in `console.log` (which death detection, recording
/// detection and `status` parsing read).
fn verify_rcon_console(rcon_client: &mut RconClient) {
    let nonce = format!(
        "{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    );
    let marker = format!("[Demo Analysis] RCON debug check {nonce}");
    let log_path = find_tf2_root_dir().map(|d| d.join("console.log"));
    let start_pos = log_path.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len());
    debug_log!("[RCON check] Echoing \"{marker}\" into the TF2 console");
    match rcon_client.send_command(&format!("echo \"{marker}\"")) {
        Ok(reply) => debug_log!(
            "[RCON check] RCON reply: {:?} -> {}",
            reply.trim(),
            if reply.contains(&nonce) {
                "contains the marker: TF2 ran the command"
            } else {
                "marker NOT in the reply (TF2 may still have run it, see console.log below)"
            }
        ),
        Err(e) => {
            debug_log!("[RCON check] FAILED to send the echo command: {e}");
            return;
        }
    }
    let Some(log_path) = log_path else {
        debug_log!("[RCON check] TF2 folder not found, console.log cannot be checked");
        return;
    };
    let started = Instant::now();
    loop {
        if read_log_since(&log_path, start_pos.unwrap_or(0)).map_or(false, |t| t.contains(&nonce)) {
            debug_log!(
                "[RCON check] OK: the marker appeared in {} after {} ms (RCON commands run in TF2 and console.log is written)",
                log_path.display(),
                started.elapsed().as_millis()
            );
            return;
        }
        if started.elapsed() >= Duration::from_secs(3) {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    debug_log!(
        "[RCON check] FAILED: the marker did not appear in {} within 3 s ({}). Death detection, recording detection and marked cheater warnings will not work; \
         check that this is the folder of the running TF2 or add -condebug to the launch options.",
        log_path.display(),
        match std::fs::metadata(&log_path) {
            Ok(m) => format!("file is {} bytes, was {:?}", m.len(), start_pos),
            Err(e) => format!("file not available: {e}"),
        }
    );
}

/// Publish enabled states, thresholds and filtering together so a scan sees a single revision.
#[derive(Default)]
pub struct LiveSettings {
    pub revision: u64,
    pub algos: HashMap<String, bool>,
    pub params: HashMap<String, Parameters>,
}

impl LiveSettings {
    pub fn update(&mut self, algos: HashMap<String, bool>, mut params: HashMap<String, Parameters>) {
        params.retain(|name, _| name == "general_settings" || algos.get(name) == Some(&true));
        params.insert("general_settings".into(), GeneralSettings::from_config(&params).to_parameters());
        if self.algos != algos || self.params != params {
            self.revision += 1;
            self.algos = algos;
            self.params = params;
        }
    }
}

/// Background worker managing real-time demo detection, death tracking, scanning, and RCON notifications.
pub struct RealTimeScanner {
    enabled: Arc<AtomicBool>,
    config: Arc<Mutex<RealTimeScanConfig>>,
    settings: Arc<Mutex<LiveSettings>>,
    reported_ids: Arc<Mutex<HashSet<u64>>>,
    /// Players announced in party chat when they are on the server: steam id → their tags
    /// (e.g. attributes from TF2BD playerlists).
    tagged_players: Arc<Mutex<std::collections::HashMap<u64, String>>>,
    /// Holds the scans back while a manual rescan of the whole demo is running and receives its results.
    gate: Arc<LiveScanGate>,
    tx: std::sync::mpsc::Sender<RealTimeScanEvent>,
}

impl RealTimeScanner {
    pub fn new(
        enabled: Arc<AtomicBool>,
        config: Arc<Mutex<RealTimeScanConfig>>,
        settings: Arc<Mutex<LiveSettings>>,
        reported_ids: Arc<Mutex<HashSet<u64>>>,
        tagged_players: Arc<Mutex<std::collections::HashMap<u64, String>>>,
        gate: Arc<LiveScanGate>,
        tx: std::sync::mpsc::Sender<RealTimeScanEvent>,
    ) -> Self {
        Self {
            enabled,
            config,
            settings,
            reported_ids,
            tagged_players,
            gate,
            tx,
        }
    }

    /// Attempts to establish an RCON connection and configure `con_logfile console.log`.
    fn try_connect_rcon(
        &self,
        rcon_client: &mut RconClient,
        last_reconnect_attempt: &mut Instant,
        reconnect_backoff: &mut Duration,
        has_pending_alerts: bool,
    ) -> bool {
        *last_reconnect_attempt = Instant::now();
        match rcon_client.connect() {
            Ok(()) => {
                debug_log!("[Live Scanner] RCON connected to {}", rcon_client.config.server_address);
                if let Err(e) = rcon_client.send_command("con_logfile console.log") {
                    debug_log!("[Live Scanner] Sending con_logfile failed: {e}");
                }
                if crate::util::debug_log::diagnostics_enabled() && rcon_client.is_connected() {
                    verify_rcon_console(rcon_client);
                }
                let _ = self.tx.send(RealTimeScanEvent::RconStatus("Connected ✓".to_string()));
                *reconnect_backoff = Duration::from_secs(5);
                true
            }
            Err(e) if e.contains("invalid password") => {
                // TF2 bans 127.0.0.1 from RCON (until it is restarted) after a few wrong
                // passwords, so a wrong one is only retried once the password or port changes.
                *reconnect_backoff = Duration::MAX;
                live_elog!("[Live Scanner] {e} — not retrying until the RCON settings change");
                let _ = self.tx.send(RealTimeScanEvent::RconStatus(format!(
                    "Disconnected: {e} (not retried until the RCON settings change)"
                )));
                false
            }
            Err(e) => {
                let max_backoff = if has_pending_alerts {
                    Duration::from_secs(5)
                } else {
                    Duration::from_secs(30)
                };
                *reconnect_backoff = reconnect_backoff.saturating_mul(2).min(max_backoff);
                live_elog!("[Live Scanner] RCON connection failed: {e}");
                let _ = self.tx.send(RealTimeScanEvent::RconStatus(format!(
                    "Disconnected (retry in {}s): {}",
                    reconnect_backoff.as_secs(),
                    e
                )));
                false
            }
        }
    }

    /// Flushes queued cheat alerts and vote summaries to TF2 party chat. If the RCON socket
    /// dropped during a scan (e.g. idle close or HDD hitch) and alerts are still pending,
    /// attempts one immediate reconnect before leaving remaining alerts queued for retry.
    #[allow(clippy::too_many_arguments)]
    fn flush_pending_party_messages(
        &self,
        cfg: &RealTimeScanConfig,
        ignored_recorder: Option<u64>,
        alert_queue: &mut PartyAlertQueue,
        pending_vote_lines: &mut VecDeque<String>,
        rcon_client: &mut RconClient,
        prev_rcon_connected: &mut Option<bool>,
        last_reconnect_attempt: &mut Instant,
        reconnect_backoff: &mut Duration,
    ) -> usize {
        let was_connected = rcon_client.is_connected();
        let mut sent_alerts = 0usize;
        if cfg.party_chat_alerts {
            sent_alerts += alert_queue.flush_rcon(rcon_client, ignored_recorder);
        }
        if cfg.vote_notifications {
            flush_party_lines(rcon_client, pending_vote_lines);
        }

        let still_pending = (cfg.party_chat_alerts && alert_queue.pending_len() > 0)
            || (cfg.vote_notifications && !pending_vote_lines.is_empty());

        let can_retry_now = was_connected
            || last_reconnect_attempt.elapsed() >= (*reconnect_backoff).min(Duration::from_secs(5));
        if still_pending
            && !rcon_client.is_connected()
            && can_retry_now
            && !cfg.password.trim().is_empty()
            && *reconnect_backoff != Duration::MAX
        {
            debug_log!(
                "[Live Scanner] RCON disconnected with {} pending alert(s) / {} pending vote line(s) — attempting immediate reconnect",
                alert_queue.pending_len(),
                pending_vote_lines.len()
            );
            if self.try_connect_rcon(rcon_client, last_reconnect_attempt, reconnect_backoff, true) {
                if cfg.party_chat_alerts {
                    sent_alerts += alert_queue.flush_rcon(rcon_client, ignored_recorder);
                }
                if cfg.vote_notifications {
                    flush_party_lines(rcon_client, pending_vote_lines);
                }
            }
        }

        sync_rcon_connected_event(&self.tx, rcon_client, prev_rcon_connected);
        sent_alerts
    }

    /// Takes over the results of a manual rescan of `demo_path`, if there are any: they replace all
    /// detections found so far, enqueue/deliver any newly visible party chat alerts, and the next
    /// scan starts where the rescan ended.
    #[allow(clippy::too_many_arguments)]
    fn adopt_manual_rescan(
        &self,
        live_progress: &mut LiveScanProgress,
        demo_path: &Path,
        cfg: &RealTimeScanConfig,
        recorder_id_from_demo: &mut Option<u64>,
        vote_notifier: &mut Option<VoteNotifier>,
        pending_vote_lines: &mut VecDeque<String>,
        alert_queue: &mut PartyAlertQueue,
        rcon_client: &mut RconClient,
        prev_rcon_connected: &mut Option<bool>,
        last_reconnect_attempt: &mut Instant,
        reconnect_backoff: &mut Duration,
    ) {
        // Consume the handover if it matches `demo_path` OR if it was a manual scan of a finished
        // (non-recording) demo; leave a newer actively-recording demo's handover untouched until
        // discovery switches `active_demo` to it.
        let Some(mut rescan) = self.gate.take_rescan_if(|r| {
            same_demo_path(&r.demo_path, demo_path) || !is_demo_actively_recording(&r.demo_path)
        }) else {
            return;
        };
        let general_settings = {
            let saved = self.settings.lock().unwrap_or_else(|e| e.into_inner());
            if rescan.revision != saved.revision { return; }
            GeneralSettings::from_config(&saved.params)
        };
        if !same_demo_path(&rescan.demo_path, demo_path) {
            return;
        }
        live_log!(
            "[Live Scanner] Manual rescan adopted ({} detections, up to tick {})",
            rescan.detections.len(),
            rescan.analysed_until
        );
        let player_names = std::mem::take(&mut rescan.player_names);
        let rescan_until = rescan.analysed_until;
        if recorder_id_from_demo.is_none() {
            *recorder_id_from_demo = rescan.recorder_id;
        }
        live_progress.adopt_rescan(rescan);

        let ignored_recorder = if cfg.ignore_recorder {
            local_steam_id().or(*recorder_id_from_demo)
        } else {
            None
        };

        if let Some(notifier) = vote_notifier.as_mut() {
            let vote_lines = notifier.collect(&live_progress.raw_detections, rescan_until);
            for line in notifier.console_lines(&live_progress.raw_detections) {
                live_log!("[Live Scanner] {line}");
            }
            pending_vote_lines.extend(vote_lines);
        }

        let filtered = general_settings.filter_detections(&live_progress.raw_detections);
        alert_queue.sync_detections(
            &filtered,
            |id| player_names.get(&id).cloned().unwrap_or_else(|| id.to_string()),
            ignored_recorder,
            cfg.party_chat_alerts,
        );

        let sent = self.flush_pending_party_messages(
            cfg,
            ignored_recorder,
            alert_queue,
            pending_vote_lines,
            rcon_client,
            prev_rcon_connected,
            last_reconnect_attempt,
            reconnect_backoff,
        );
        if sent > 0 {
            let _ = self.tx.send(RealTimeScanEvent::PartyAlertsSent(sent));
        }
    }

    /// Spawns the background scanner thread.
    pub fn spawn(self) -> std::thread::JoinHandle<()> {
        std::thread::Builder::new()
            .name("live-scanner".to_string())
            .spawn(move || {
                // A panic must not end live scanning and RCON for the rest of the session: the loop
                // starts over (reconnecting RCON, picking the recording up again) after a pause.
                loop {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_loop())) {
                        Ok(()) => break,
                        Err(panic) => {
                            let msg = panic
                                .downcast_ref::<&str>()
                                .map(|s| s.to_string())
                                .or_else(|| panic.downcast_ref::<String>().cloned())
                                .unwrap_or_else(|| "unknown error".to_string());
                            live_elog!("[Live Scanner] Crashed ({msg}), restarting");
                            let _ = self.tx.send(RealTimeScanEvent::RconConnected(false));
                            let _ = self
                                .tx
                                .send(RealTimeScanEvent::RconStatus(format!("Live scanner crashed, restarting: {msg}")));
                            std::thread::sleep(Duration::from_secs(2));
                        }
                    }
                }
            })
            .expect("Failed to spawn live scanner thread")
    }

    fn run_loop(&self) {
        let mut rcon_client = RconClient::default();
        let mut prev_rcon_connected: Option<bool> = None;
        let mut active_demo: Option<PathBuf> = None;
        let mut recorder_name: Option<String> = None;
        // Recorder resolved from the scanned demo, used when Steam's logged in account is unknown
        let mut recorder_id_from_demo: Option<u64> = None;
        let mut death_tracker: Option<DeathTracker> = None;
        let mut alert_queue = PartyAlertQueue::default();
        let mut live_progress = LiveScanProgress::default();
        // Only exists while vote notifications are enabled
        let mut vote_notifier: Option<VoteNotifier> = None;
        let mut pending_vote_lines: VecDeque<String> = VecDeque::new();
        let mut last_scan_time = Instant::now();
        let mut last_death_scan_time = Instant::now();
        // A scan was due while a manual rescan was running and starts as soon as that has finished
        let mut scan_pending = false;
        let mut last_reconnect_attempt = Instant::now() - Duration::from_secs(60);
        let mut reconnect_backoff = Duration::from_secs(5);
        // Marked cheaters and tagged players currently on the server that were already announced.
        let mut warned_marked: HashSet<u64> = HashSet::new();
        let mut warned_tagged: HashSet<u64> = HashSet::new();
        let mut last_status_request = Instant::now() - STATUS_POLL_INTERVAL;
        // (console.log position before `status` was sent, time it was sent)
        let mut pending_status: Option<(u64, Instant)> = None;
        let mut console_demo_tracker = ConsoleDemoTracker::default();
        let mut tf2_dir_cache = CachedTf2Dir::new();
        let mut last_fallback_search = Instant::now() - Duration::from_secs(60);
        let mut fallback_search_cooldown = Duration::ZERO;
        // `--debug`: last logged states, so the log only gets a line when something changes
        let mut dbg_enabled: Option<bool> = None;
        let mut dbg_config = String::new();
        let mut dbg_tf_dir: Option<Option<PathBuf>> = None;
        let mut dbg_console_log: Option<String> = None;
        let mut dbg_console_demo: Option<Option<PathBuf>> = None;
        let mut dbg_fallback_demo: Option<Option<PathBuf>> = None;
        let mut dbg_no_recorder: Option<PathBuf> = None;
        let mut dbg_last_search_trace = Instant::now() - Duration::from_secs(3600);
        debug_log!("[Live Scanner] Thread started");

        while !std::thread::panicking() {
            std::thread::sleep(Duration::from_millis(600));

            let enabled = self.enabled.load(Ordering::Relaxed);
            if dbg_enabled != Some(enabled) {
                dbg_enabled = Some(enabled);
                debug_log!("[Live Scanner] Live scanning {}", if enabled { "ENABLED" } else { "disabled" });
            }
            if !enabled {
                if rcon_client.is_connected() {
                    rcon_client.disconnect();
                    let _ = self.tx.send(RealTimeScanEvent::RconStatus("Disconnected".to_string()));
                    let _ = self.tx.send(RealTimeScanEvent::RconConnected(false));
                }
                prev_rcon_connected = Some(false);
                active_demo = None;
                recorder_name = None;
                recorder_id_from_demo = None;
                death_tracker = None;
                alert_queue.clear();
                pending_vote_lines.clear();
                live_progress = LiveScanProgress::default();
                scan_pending = false;
                let _ = self.gate.take_rescan();
                vote_notifier = None;
                warned_marked.clear();
                warned_tagged.clear();
                pending_status = None;
                console_demo_tracker = ConsoleDemoTracker::default();
                fallback_search_cooldown = Duration::ZERO;
                reconnect_backoff = Duration::from_secs(5);
                last_reconnect_attempt = Instant::now() - Duration::from_secs(60);
                continue;
            }

            let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let tf_dir = tf2_dir_cache.get();
            if crate::util::debug_log::enabled() {
                let summary = format!(
                    "port={} password={} scan_on_death={} scan_periodic_too={} interval={}s party_chat_alerts={} \
                     warn_marked_cheaters={} vote_notifications={} ignore_recorder={}",
                    cfg.port,
                    if cfg.password.trim().is_empty() { "empty".to_string() } else { format!("{} chars", cfg.password.chars().count()) },
                    cfg.scan_on_death,
                    cfg.scan_periodic_too,
                    cfg.scan_interval_seconds,
                    cfg.party_chat_alerts,
                    cfg.warn_marked_cheaters,
                    cfg.vote_notifications,
                    cfg.ignore_recorder
                );
                if summary != dbg_config {
                    debug_log!("[Live Scanner] Settings: {summary}");
                    dbg_config = summary;
                }
                if dbg_tf_dir.as_ref() != Some(&tf_dir) {
                    debug_log!("[Live Scanner] TF2 folder: {:?}", tf_dir);
                    dbg_tf_dir = Some(tf_dir.clone());
                }
                let log_state = match tf_dir.as_ref().map(|d| d.join("console.log")) {
                    None => "no TF2 folder".to_string(),
                    Some(p) => match open_recording_file(&p) {
                        Ok(_) => "readable".to_string(),
                        Err(e) => format!("NOT readable: {e}"),
                    },
                };
                if dbg_console_log.as_ref() != Some(&log_state) {
                    debug_log!("[Live Scanner] console.log: {log_state}");
                    dbg_console_log = Some(log_state);
                }
            }
            let ignored_recorder = if cfg.ignore_recorder {
                local_steam_id().or(recorder_id_from_demo)
            } else {
                None
            };

            // Turning the setting on mid-demo only announces the votes from then on.
            if cfg.vote_notifications {
                vote_notifier.get_or_insert_with(VoteNotifier::new);
            } else {
                vote_notifier = None;
                pending_vote_lines.clear();
            }
            let revision = self.settings.lock().unwrap_or_else(|e| e.into_inner()).revision;
            if live_progress.use_revision(revision) {
                // Invalidate queued provisional alerts, preserving already sent notifications.
                alert_queue.clear_pending();
                debug_log!("[Live Scanner] Updated settings, next scan starts at tick 0");
            }
            if !cfg.party_chat_alerts {
                alert_queue.clear_pending();
            }
            alert_queue.drop_ignored(ignored_recorder);

            // Maintain RCON connection
            let target_addr = format!("127.0.0.1:{}", cfg.port);
            if rcon_client.config.server_address != target_addr
                || rcon_client.config.password != cfg.password
            {
                rcon_client.disconnect();
                rcon_client.config.server_address = target_addr;
                rcon_client.config.password = cfg.password.clone();
                reconnect_backoff = Duration::from_secs(5);
                last_reconnect_attempt = Instant::now() - Duration::from_secs(60);
            }

            let has_pending_alerts = (cfg.party_chat_alerts && alert_queue.pending_len() > 0)
                || (cfg.vote_notifications && !pending_vote_lines.is_empty());

            if !rcon_client.is_connected() {
                if cfg.password.trim().is_empty() {
                    if prev_rcon_connected != Some(false) {
                        debug_log!("[Live Scanner] No RCON password configured: not connecting (scans fall back to the interval)");
                        let _ = self.tx.send(RealTimeScanEvent::RconStatus("No password configured".to_string()));
                    }
                } else {
                    let effective_backoff = if has_pending_alerts && reconnect_backoff != Duration::MAX {
                        reconnect_backoff.min(Duration::from_secs(5))
                    } else {
                        reconnect_backoff
                    };
                    if last_reconnect_attempt.elapsed() >= effective_backoff {
                        self.try_connect_rcon(
                            &mut rcon_client,
                            &mut last_reconnect_attempt,
                            &mut reconnect_backoff,
                            has_pending_alerts,
                        );
                    }
                }
            }

            sync_rcon_connected_event(&self.tx, &rcon_client, &mut prev_rcon_connected);

            // Adopt any manual rescan for the active demo right away so party chat alerts are
            // delivered without waiting behind status polling or demo directory discovery.
            if let Some(ref active_path) = active_demo {
                self.adopt_manual_rescan(
                    &mut live_progress,
                    active_path,
                    &cfg,
                    &mut recorder_id_from_demo,
                    &mut vote_notifier,
                    &mut pending_vote_lines,
                    &mut alert_queue,
                    &mut rcon_client,
                    &mut prev_rcon_connected,
                    &mut last_reconnect_attempt,
                    &mut reconnect_backoff,
                );
            }

            // Flush any queued party alerts / vote summaries whenever RCON is connected,
            // including right after a reconnect or while a manual rescan holds the scan gate.
            let currently_connected =
                sync_rcon_connected_event(&self.tx, &rcon_client, &mut prev_rcon_connected);
            if currently_connected {
                let flushed = self.flush_pending_party_messages(
                    &cfg,
                    ignored_recorder,
                    &mut alert_queue,
                    &mut pending_vote_lines,
                    &mut rcon_client,
                    &mut prev_rcon_connected,
                    &mut last_reconnect_attempt,
                    &mut reconnect_backoff,
                );
                if flushed > 0 {
                    let _ = self.tx.send(RealTimeScanEvent::PartyAlertsSent(flushed));
                }
            }

            // Warn about marked cheaters and tagged players present on the server
            let currently_connected =
                sync_rcon_connected_event(&self.tx, &rcon_client, &mut prev_rcon_connected);
            let watch_tagged = !self.tagged_players.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            if !currently_connected || !(cfg.warn_marked_cheaters || watch_tagged) {
                warned_marked.clear();
                warned_tagged.clear();
                pending_status = None;
            } else if let Some(log_path) = tf_dir.as_ref().map(|d| d.join("console.log")) {
                if let Some((pos, sent_at)) = pending_status {
                    if sent_at.elapsed() >= STATUS_REPLY_DELAY {
                        pending_status = None;
                        let status_text = read_log_since(&log_path, pos);
                        debug_log!(
                            "[Live Scanner] status reply: {}",
                            match &status_text {
                                Some(t) => format!("{} bytes in console.log, {} players parsed", t.len(), parse_status_players(t).len()),
                                None => format!("could not read {}", log_path.display()),
                            }
                        );
                        if let Some(text) = status_text {
                            let players = parse_status_players(&text);
                            if !players.is_empty() {
                                let marked = if cfg.warn_marked_cheaters {
                                    self.reported_ids.lock().unwrap_or_else(|e| e.into_inner()).clone()
                                } else {
                                    HashSet::new()
                                };
                                let tags: Vec<Option<String>> = {
                                    let tagged = self.tagged_players.lock().unwrap_or_else(|e| e.into_inner());
                                    players.iter().map(|(id, _)| tagged.get(id).cloned()).collect()
                                };
                                let present: HashSet<u64> = players.iter().map(|(id, _)| *id).collect();
                                // Forget players who left so they are announced again if they rejoin.
                                warned_marked.retain(|id| present.contains(id));
                                warned_tagged.retain(|id| present.contains(id));
                                let mut announced = Vec::new();
                                for ((id, name), tag) in players.iter().zip(tags) {
                                    if ignored_recorder == Some(*id) {
                                        continue;
                                    }
                                    let is_marked = marked.contains(id) && !warned_marked.contains(id);
                                    let tag_to_warn = tag.filter(|_| !warned_tagged.contains(id));
                                    let alert = match (is_marked, &tag_to_warn) {
                                        (true, Some(tag)) => format!("[Analyser] Marked cheater on server ({tag}): {name}"),
                                        (true, None) => format!("[Analyser] Marked cheater on server: {name}"),
                                        // TF2BD playerlist entries are not necessarily cheaters
                                        (false, Some(tag)) => format!("[Analyser] Marked player on server ({tag}): {name}"),
                                        (false, None) => continue,
                                    };
                                    match rcon_client.send_party_chat(&alert) {
                                        Ok(_) => {
                                            live_log!("[Live Scanner] Party alert sent: {alert}");
                                            if is_marked {
                                                warned_marked.insert(*id);
                                            }
                                            if tag_to_warn.is_some() {
                                                warned_tagged.insert(*id);
                                            }
                                            announced.push(name.clone());
                                            std::thread::sleep(Duration::from_millis(300));
                                        }
                                        Err(e) => {
                                            debug_log!("[Live Scanner] Party chat send failed: {e}");
                                            break;
                                        }
                                    }
                                }
                                if !announced.is_empty() {
                                    let _ = self.tx.send(RealTimeScanEvent::MarkedCheatersOnServer(announced));
                                }
                            }
                        }
                    }
                } else if last_status_request.elapsed() >= STATUS_POLL_INTERVAL {
                    last_status_request = Instant::now();
                    let pos = std::fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
                    match rcon_client.send_command("status") {
                        Ok(_) => pending_status = Some((pos, Instant::now())),
                        Err(e) => debug_log!("[Live Scanner] status command failed: {e}"),
                    }
                }
            }
            sync_rcon_connected_event(&self.tx, &rcon_client, &mut prev_rcon_connected);

            // The demo the console says is being recorded (right from the start, whatever the file's age)
            let console_demo = tf_dir.as_deref().and_then(|dir| console_demo_tracker.poll(dir));
            if dbg_console_demo.as_ref() != Some(&console_demo) {
                debug_log!(
                    "[Live Scanner] console.log says recording: {:?} (last 'Recording to' line: {:?})",
                    console_demo,
                    console_demo_tracker.recording
                );
                dbg_console_demo = Some(console_demo.clone());
            }

            // Check if active demo is still being recorded
            let still_recording = if let Some(ref path) = active_demo {
                if let Ok(meta) = path.metadata() {
                    // A newer recording announced in the console replaces the active one
                    console_demo.as_ref().map_or(true, |c| same_demo_path(c, path))
                        && meta.len() >= 1072
                        && (console_demo.as_ref().is_some_and(|c| same_demo_path(c, path))
                            || meta.modified().map_or(false, |m| m.elapsed().map_or(false, |e| e.as_secs() <= 90)))
                        && is_demo_actively_recording(path)
                } else {
                    false
                }
            } else {
                false
            };

            if !still_recording {
                if let Some(path) = active_demo.take() {
                    live_log!("[Live Scanner] Recording stopped: {} — no longer scanning it", path.display());
                    // Announce a votekick that was still going on when the recording ended
                    if let Some(notifier) = vote_notifier.as_mut() {
                        pending_vote_lines.extend(notifier.flush(&live_progress.raw_detections));
                    }
                    flush_party_lines(&mut rcon_client, &mut pending_vote_lines);
                    sync_rcon_connected_event(&self.tx, &rcon_client, &mut prev_rcon_connected);
                    pending_vote_lines.clear();
                    vote_notifier = None;
                    recorder_name = None;
                    recorder_id_from_demo = None;
                    death_tracker = None;
                    alert_queue.clear();
                    live_progress = LiveScanProgress::default();
                    scan_pending = false;
                    let _ = self.tx.send(RealTimeScanEvent::RecordingStopped(path));
                }
            }

            let current_demo = if still_recording {
                active_demo.clone()
            } else {
                // Console output first, then the newest demo file being written as fallback
                console_demo.clone().or_else(|| {
                    if last_fallback_search.elapsed() < fallback_search_cooldown {
                        return None;
                    }
                    let search_dirs = tf_dir
                        .as_deref()
                        .map(demo_search_dirs_from_tf_dir)
                        .unwrap_or_default();
                    let started = Instant::now();
                    let trace_now = crate::util::debug_log::enabled()
                        && dbg_last_search_trace.elapsed() >= Duration::from_secs(30);
                    let found = if trace_now {
                        dbg_last_search_trace = Instant::now();
                        find_recording_demo_in_dirs(
                            &search_dirs,
                            Some(&mut |line| debug_log!("[Live Scanner] {line}")),
                        )
                    } else {
                        find_recording_demo_in_dirs(&search_dirs, None)
                    };
                    let elapsed = started.elapsed();
                    last_fallback_search = Instant::now();
                    fallback_search_cooldown = if elapsed > Duration::from_millis(150) {
                        debug_log!(
                            "[Live Scanner] Fallback demo directory scan took {} ms — throttling next fallback check",
                            elapsed.as_millis()
                        );
                        (elapsed * 2).min(Duration::from_secs(5))
                    } else {
                        Duration::ZERO
                    };
                    if dbg_fallback_demo.as_ref() != Some(&found) {
                        debug_log!("[Live Scanner] Recording demo by file time: {:?}", found);
                        dbg_fallback_demo = Some(found.clone());
                    }
                    found
                })
            };

            // If a manual rescan finished for an actively recording demo before discovery picked
            // it up, recognize it immediately so its party chat alerts are not delayed.
            let current_demo = current_demo.or_else(|| {
                let rescan_path = self.gate.peek_rescan_path()?;
                if is_demo_actively_recording(&rescan_path) {
                    Some(rescan_path)
                } else {
                    // Discard manual rescans of finished (non-recording) demos.
                    let _ = self.gate.take_rescan_if(|r| same_demo_path(&r.demo_path, &rescan_path));
                    None
                }
            });

            let demo_path = match current_demo {
                Some(p) => p,
                None => {
                    active_demo = None;
                    recorder_name = None;
                    continue;
                }
            };

            // If a new recording demo was started:
            if !active_demo.as_ref().is_some_and(|p| same_demo_path(p, &demo_path)) {
                active_demo = Some(demo_path.clone());
                alert_queue.clear();
                pending_vote_lines.clear();
                live_progress = LiveScanProgress::default();
                scan_pending = false;
                vote_notifier = cfg.vote_notifications.then(VoteNotifier::new);
                recorder_name = get_demo_recorder_name(&demo_path);
                recorder_id_from_demo = None;

                if let Some(ref tf_dir) = tf_dir {
                    let log_path = tf_dir.join("console.log");
                    death_tracker = Some(DeathTracker::new(log_path));
                }

                last_scan_time = Instant::now();
                last_death_scan_time = Instant::now();
                live_log!("[Live Scanner] Detected recording demo: {} (Recorder: {:?})", demo_path.display(), recorder_name);
                let _ = self.tx.send(RealTimeScanEvent::DemoDetected {
                    demo_path: demo_path.clone(),
                    recorder_name: recorder_name.clone(),
                });
            } else if recorder_name.is_none() {
                recorder_name = get_demo_recorder_name(&demo_path);
            }

            // A manual rescan of the whole demo (Analyse button) replaces everything found so far.
            // The next scan then covers what was recorded after the point the rescan ended at.
            self.adopt_manual_rescan(
                &mut live_progress,
                &demo_path,
                &cfg,
                &mut recorder_id_from_demo,
                &mut vote_notifier,
                &mut pending_vote_lines,
                &mut alert_queue,
                &mut rcon_client,
                &mut prev_rcon_connected,
                &mut last_reconnect_attempt,
                &mut reconnect_backoff,
            );
            let currently_connected = rcon_client.is_connected();

            // Check if scan should trigger
            let mut should_scan = scan_pending;
            let interval = cfg.scan_interval_seconds.max(5);

            if cfg.scan_on_death && currently_connected {
                // When scan_on_death is enabled and RCON is working as intended:
                // Wait for player death; periodic scanning only runs if `scan_periodic_too` is set
                // (a death scan resets the interval timer, so whichever comes first wins).
                if cfg.scan_periodic_too && last_scan_time.elapsed().as_secs() >= interval {
                    should_scan = true;
                }
                if let Some(ref mut dt) = death_tracker {
                    let rec_name = recorder_name.as_deref().unwrap_or("");
                    if rec_name.is_empty() && dbg_no_recorder.as_ref() != Some(&demo_path) {
                        debug_log!("[Live Scanner] Recorder name unknown (empty demo header nick): death detection cannot work");
                        dbg_no_recorder = Some(demo_path.clone());
                    }
                    if !rec_name.is_empty() && dt.check_death(rec_name) {
                        // Debounce death triggers with 5-second cooldown
                        if last_death_scan_time.elapsed().as_secs() >= 5 {
                            live_log!("[Live Scanner] Player death detected for '{rec_name}' — triggering scan");
                            let _ = self.tx.send(RealTimeScanEvent::DeathDetected { victim: rec_name.to_string() });
                            should_scan = true;
                            last_death_scan_time = Instant::now();
                        }
                    }
                }
            } else {
                // Either scan_on_death is disabled OR RCON is not connected:
                // Fall back to periodic scanning on the configured interval.
                if last_scan_time.elapsed().as_secs() >= interval {
                    if cfg.scan_on_death && !currently_connected {
                        live_log!("[Live Scanner] RCON not connected — falling back to periodic scan (every {}s)", interval);
                    }
                    should_scan = true;
                }
            }

            if should_scan {
                // Live scans wait while a manual rescan of the whole demo is running
                let Some(_scan_permit) = self.gate.try_begin_live_scan() else {
                    scan_pending = true;
                    continue;
                };
                scan_pending = false;
                last_scan_time = Instant::now();
                // A rescan that finished since the check above
                self.adopt_manual_rescan(
                    &mut live_progress,
                    &demo_path,
                    &cfg,
                    &mut recorder_id_from_demo,
                    &mut vote_notifier,
                    &mut pending_vote_lines,
                    &mut alert_queue,
                    &mut rcon_client,
                    &mut prev_rcon_connected,
                    &mut last_reconnect_attempt,
                    &mut reconnect_backoff,
                );
                let scan_epoch = self.gate.epoch();

                let bytes = match read_recording_demo_bytes(&demo_path) {
                    Ok(b) if b.len() >= 1072 => b,
                    Ok(b) => {
                        debug_log!("[Live Scanner] Demo too short to scan yet ({} bytes): {}", b.len(), demo_path.display());
                        continue;
                    }
                    Err(e) => {
                        debug_log!("[Live Scanner] Reading {} FAILED: {e} (kind {:?}, os error {:?})", demo_path.display(), e.kind(), e.raw_os_error());
                        continue;
                    }
                };

                let (mut algorithms, votes_enabled_by_user, general_settings, revision) = {
                    let saved = self.settings.lock().unwrap_or_else(|e| e.into_inner());
                    (
                        build_configured_algorithms(&saved.algos, &saved.params),
                        saved.algos.get(VOTE_ALGORITHM).copied().unwrap_or(false),
                        GeneralSettings::from_config(&saved.params),
                        saved.revision,
                    )
                };
                if live_progress.use_revision(revision) {
                    alert_queue.clear_pending();
                }
                if vote_notifier.is_some() {
                    ensure_vote_algorithm(&mut algorithms);
                }

                if algorithms.is_empty() {
                    debug_log!("[Live Scanner] No algorithms enabled for live scans, nothing to scan");
                    continue;
                }

                let mut algorithm_names: Vec<String> =
                    algorithms.iter().map(|a| a.algorithm_name().to_string()).collect();
                algorithm_names.sort();
                // These run on the whole demo in every scan, the others only on the part since the last
                let whole_demo_algorithms: HashSet<String> = algorithms
                    .iter()
                    .filter(|a| a.needs_whole_demo())
                    .map(|a| a.algorithm_name().to_string())
                    .collect();
                if bytes.len() < live_progress.analysed_bytes {
                    // The file shrank: a new recording replaced the old one under the same name.
                    live_progress = LiveScanProgress::default();
                    alert_queue.clear();
                    pending_vote_lines.clear();
                    vote_notifier = cfg.vote_notifications.then(VoteNotifier::new);
                }
                live_progress.use_revision(revision);
                let from_tick = live_progress.next_start_tick(&algorithm_names);

                println!(
                    "[Live Scanner] Scanning live demo: {} ({} KB) from tick {}",
                    demo_path.display(),
                    bytes.len() / 1024,
                    from_tick
                );
                let _ = self.tx.send(RealTimeScanEvent::ScanStarted(demo_path.clone()));

                // Live scans run single-threaded on this thread so they don't compete with the game
                // (or a manual analysis) for the CPU; only manual analyses use the worker pool.
                let scan_started = Instant::now();
                let scan_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let demo = Demo::new(&bytes);
                    analyse_sequential_from_tick(&demo, algorithms, from_tick).map(|mut analyser| {
                        analyser.algorithms.clear();
                        analyser
                    })
                }));

                match &scan_res {
                    Ok(Ok(_)) => debug_log!("[Live Scanner] Analysis took {} ms", scan_started.elapsed().as_millis()),
                    Ok(Err(e)) => debug_log!("[Live Scanner] Analysis FAILED after {} ms: {e}", scan_started.elapsed().as_millis()),
                    Err(panic) => debug_log!(
                        "[Live Scanner] Analysis PANICKED after {} ms: {}",
                        scan_started.elapsed().as_millis(),
                        panic
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| panic.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown error".to_string())
                    ),
                }
                if self.settings.lock().unwrap_or_else(|e| e.into_inner()).revision != revision {
                    debug_log!("[Live Scanner] Discarded results from outdated settings");
                    scan_pending = true;
                    continue;
                }
                if let Ok(Ok(mut analyser)) = scan_res {
                    // Still in the signon data: the next scan starts from the beginning again
                    let scanned_until = analysed_until(&analyser);
                    if let Some(until) = scanned_until {
                        live_progress.analysed_until =
                            Some(live_progress.analysed_until.map_or(until, |t| t.max(until)));
                    }
                    let analysed_until = scanned_until.unwrap_or(0);
                    live_progress.analysed_bytes = bytes.len();
                    live_progress.algorithm_names = algorithm_names;
                    if recorder_id_from_demo.is_none() {
                        recorder_id_from_demo = demo_recorder_id(&analyser);
                    }
                    let ignored_recorder = ignored_recorder.or(recorder_id_from_demo.filter(|_| cfg.ignore_recorder));
                    let all_detections = live_progress.merge(
                        std::mem::take(&mut analyser.detections),
                        from_tick,
                        &whole_demo_algorithms,
                    );
                    let vote_lines = vote_notifier
                        .as_mut()
                        .map(|notifier| {
                            let lines = notifier.collect(all_detections, analysed_until);
                            // Every individual vote goes to the console only, never the party chat
                            for line in notifier.console_lines(all_detections) {
                                live_log!("[Live Scanner] {line}");
                            }
                            lines
                        })
                        .unwrap_or_default();
                    analyser.detections = general_settings.filter_detections(all_detections);
                    if !votes_enabled_by_user {
                        // Only run for the notifications, the votes are not flags
                        analyser.detections.retain(|d| d.algorithm != VOTE_ALGORITHM);
                    }

                    let new_notifications = alert_queue.sync_detections(
                        &analyser.detections,
                        |id| {
                            analyser
                                .state
                                .get_player_name(id)
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| id.to_string())
                        },
                        ignored_recorder,
                        cfg.party_chat_alerts,
                    );

                    if cfg.vote_notifications {
                        pending_vote_lines.extend(vote_lines);
                    }
                    // Send party chat alerts through RCON ONLY if enabled; if the socket dropped
                    // during the scan, attempt one immediate reconnect so flags are not delayed.
                    let sent_count = self.flush_pending_party_messages(
                        &cfg,
                        ignored_recorder,
                        &mut alert_queue,
                        &mut pending_vote_lines,
                        &mut rcon_client,
                        &mut prev_rcon_connected,
                        &mut last_reconnect_attempt,
                        &mut reconnect_backoff,
                    );
                    let alerts_sent = sent_count > 0;

                    println!(
                        "[Live Scanner] Scan finished ({} detections, {} new notifications, alerts_sent={}, pending_alerts={})",
                        analyser.detections.len(),
                        new_notifications.len(),
                        alerts_sent,
                        alert_queue.pending_len(),
                    );
                    let _ = self.tx.send(RealTimeScanEvent::ScanFinished {
                        demo_path: demo_path.clone(),
                        analyser,
                        new_notifications,
                        alerts_sent,
                        epoch: scan_epoch,
                        revision,
                    });
                }

                // Scans are sequential, so one that is due while another is running is skipped:
                // the interval restarts when this scan has finished (not when it started, which
                // would start the next one right away after a slow scan) and deaths that happened
                // meanwhile don't trigger a scan either. The next scan continues from where this
                // one ended, so nothing is lost.
                last_scan_time = Instant::now();
                last_death_scan_time = Instant::now();
                if let (Some(dt), Some(rec_name)) = (death_tracker.as_mut(), recorder_name.as_deref()) {
                    if !rec_name.is_empty() {
                        let _ = dt.check_death(rec_name);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_revision_only_changes_for_scan_inputs() {
        let mut settings = LiveSettings::default();
        let mut enabled = HashMap::from([("example".to_string(), true)]);
        let mut params = HashMap::from([
            ("general_settings".into(), GeneralSettings::default().to_parameters()),
            ("example".into(), Parameters::from([("min_hits".into(), Parameter::Int(3))])),
        ]);
        settings.update(enabled.clone(), params.clone());
        let first = settings.revision;
        params.get_mut("general_settings").unwrap().insert("ui_scale".into(), Parameter::Int(150));
        settings.update(enabled.clone(), params.clone());
        assert_eq!(settings.revision, first);
        params.get_mut("example").unwrap().insert("min_hits".into(), Parameter::Int(8));
        settings.update(enabled.clone(), params.clone());
        assert_eq!(settings.revision, first + 1);
        params.get_mut("general_settings").unwrap().insert("sliding_window_ticks".into(), Parameter::Int(50));
        settings.update(enabled.clone(), params.clone());
        assert_eq!(settings.revision, first + 2);
        enabled.insert("example".into(), false);
        settings.update(enabled, params);
        assert_eq!(settings.revision, first + 3);
    }

    #[test]
    fn test_strip_console_timestamp() {
        let input = "10/12/2026 - 01:55:17: Kim Shii killed LESNUK with sniperrifle.";
        let expected = "Kim Shii killed LESNUK with sniperrifle.";
        assert_eq!(strip_console_timestamp(input), expected);

        let input_no_ts = "Kim Shii killed LESNUK with sniperrifle.";
        assert_eq!(strip_console_timestamp(input_no_ts), expected);

        // Multi-byte characters around the byte positions checked must not panic
        // A 2-byte char at bytes 19-20 (the reported panic), and one at bytes 9-10
        let at_20 = format!("{}é: hello", "a".repeat(19));
        assert_eq!(at_20.as_bytes()[21], b':');
        assert_eq!(strip_console_timestamp(&at_20), at_20);
        let at_10 = format!("{}é{}: hello", "a".repeat(9), "-".repeat(10));
        assert_eq!(at_10.as_bytes()[21], b':');
        assert_eq!(strip_console_timestamp(&at_10), at_10);
        for line in ["ééééééééééé: x", "a/éééééééé-ééé: yyyyyyyyyyy", "🙂🙂🙂🙂🙂-🙂🙂/ : zzzz"] {
            let _ = strip_console_timestamp(line);
        }
    }

    #[test]
    fn test_demo_recorder_id() {
        let mut analyser = CheatAnalyser::default();
        assert_eq!(demo_recorder_id(&analyser), None);
        analyser.state.header = Some(tf_demo_parser::demo::header::Header {
            demo_type: "HL2DEMO".to_string(),
            version: 3,
            protocol: 24,
            server: String::new(),
            nick: "Kim Shii\0".to_string(),
            map: String::new(),
            game: "tf".to_string(),
            duration: 0.0,
            ticks: 0,
            frames: 0,
            signon: 0,
        });
        analyser.state.player_names.insert(1, "LESNUK".to_string());
        analyser.state.player_names.insert(2, "Kim Shii".to_string());
        assert_eq!(demo_recorder_id(&analyser), Some(2));
        // A name stealer makes the recorder ambiguous
        analyser.state.player_names.insert(3, "Kim Shii".to_string());
        assert_eq!(demo_recorder_id(&analyser), None);
    }

    #[test]
    fn test_is_demo_recording_finished() {
        let path = std::env::temp_dir().join(format!("live_scan_test_{}.dem", std::process::id()));
        let mut header = vec![0u8; 1100];
        header[..8].copy_from_slice(b"HL2DEMO\0");
        header[1068..1072].copy_from_slice(&350000i32.to_le_bytes()); // signon length
        std::fs::write(&path, &header).unwrap();
        // Still recording: playback ticks and frames are zero
        assert!(!is_demo_recording_finished(&path));

        header[1060..1064].copy_from_slice(&4000i32.to_le_bytes());
        header[1064..1068].copy_from_slice(&3900i32.to_le_bytes());
        std::fs::write(&path, &header).unwrap();
        assert!(is_demo_recording_finished(&path));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_parse_status_players() {
        let status = "hostname: Test\nplayers : 2 humans, 1 bots (32 max)\n\
            # userid name                uniqueid            connected ping loss state\n\
            #      2 \"Kim \"Shii\"\"       [U:1:1234]          12:34       50    0 active\n\
            #      3 \"Bot\"               BOT                                     active\n\
            10/12/2026 - 01:55:17: #      4 \"LESNUK\"            [U:1:4294967295]    00:10       80    0 active\n";
        let players = parse_status_players(status);
        assert_eq!(players.len(), 2);
        assert_eq!(players[0], (STEAM_ID64_BASE + 1234, "Kim \"Shii\"".to_string()));
        assert_eq!(players[1].0, STEAM_ID64_BASE + 4294967295);
    }

    #[test]
    fn test_parse_death_victim() {
        assert_eq!(
            parse_death_victim("Kim Shii killed LESNUK with sniperrifle."),
            Some("LESNUK")
        );
        assert_eq!(
            parse_death_victim("Shotgun killed ChuvachokGB with rocketlauncher_directhit. (crit)"),
            Some("ChuvachokGB")
        );
        assert_eq!(
            parse_death_victim("Kim Shii suicided."),
            Some("Kim Shii")
        );
        assert_eq!(
            parse_death_victim("rlaxodnd died."),
            Some("rlaxodnd")
        );
        assert_eq!(
            parse_death_victim("Connected to 127.0.0.1:27015"),
            None
        );
    }

    fn make_det(tick: u32, player: u64, algorithm: &str) -> Detection {
        Detection {
            tick,
            algorithm: algorithm.to_string(),
            player,
            data: serde_json::Value::Null,
        }
    }

    #[test]
    fn queued_alerts_survive_disconnected_scan_and_flush_on_reconnect() {
        let mut queue = PartyAlertQueue::default();
        let dets = vec![make_det(100, 76561198000000001, "fidoo/psilent5")];
        let name_of = |id: u64| format!("Player_{id}");

        let new_notifs = queue.sync_detections(&dets, name_of, None, true);
        assert_eq!(new_notifs.len(), 1);
        assert_eq!(queue.pending_len(), 1);

        // Scan again while still disconnected: UI doesn't re-report `new_notifications`,
        // but the alert remains queued for party chat delivery.
        let new_notifs_2 = queue.sync_detections(&dets, name_of, None, true);
        assert!(new_notifs_2.is_empty());
        assert_eq!(queue.pending_len(), 1);

        // RCON reconnects and flushes
        let mut sent = Vec::new();
        let count = queue.flush_with(
            None,
            |msg| {
                sent.push(msg.to_string());
                Ok(())
            },
            |_| {},
            |_| {},
            || {},
        );
        assert_eq!(count, 1);
        assert_eq!(sent, vec!["[Analyser] Player_76561198000000001 flagged for fidoo/psilent5"]);
        assert_eq!(queue.pending_len(), 0);

        // Subsequent scans do not re-send already delivered alerts
        assert!(queue.sync_detections(&dets, name_of, None, true).is_empty());
        assert_eq!(queue.pending_len(), 0);
    }

    #[test]
    fn mid_batch_send_failure_retries_only_unsent_alerts() {
        let mut queue = PartyAlertQueue::default();
        let dets = vec![
            make_det(100, 1, "algo_a"),
            make_det(200, 2, "algo_b"),
            make_det(300, 3, "algo_c"),
        ];
        let name_of = |id: u64| format!("P{id}");
        queue.sync_detections(&dets, name_of, None, true);
        assert_eq!(queue.pending_len(), 3);

        // 1st succeeds, 2nd fails (simulating RCON disconnect mid-batch); 3rd must not be attempted.
        let mut attempts = Vec::new();
        let mut spaces = 0usize;
        let sent_first = queue.flush_with(
            None,
            |msg| {
                attempts.push(msg.to_string());
                if attempts.len() == 2 {
                    Err("Connection lost".to_string())
                } else {
                    Ok(())
                }
            },
            |_| {},
            |_| {},
            || spaces += 1,
        );
        assert_eq!(sent_first, 1);
        assert_eq!(attempts.len(), 2);
        assert_eq!(spaces, 1);
        assert_eq!(queue.pending_len(), 2);

        // Reconnect: only 2nd and 3rd are sent, 1st is never duplicated.
        let mut resent = Vec::new();
        let sent_second = queue.flush_with(
            None,
            |msg| {
                resent.push(msg.to_string());
                Ok(())
            },
            |_| {},
            |_| {},
            || {},
        );
        assert_eq!(sent_second, 2);
        assert_eq!(
            resent,
            vec![
                "[Analyser] P2 flagged for algo_b",
                "[Analyser] P3 flagged for algo_c",
            ]
        );
        assert_eq!(queue.pending_len(), 0);
    }

    #[test]
    fn retracted_detection_is_pruned_and_player_name_is_refreshed() {
        let mut queue = PartyAlertQueue::default();
        let dets1 = vec![
            make_det(100, 10, "algo_a"),
            make_det(200, 20, "algo_b"),
        ];
        // Initially player 10's name wasn't resolved yet
        queue.sync_detections(&dets1, |id| id.to_string(), None, true);
        assert_eq!(queue.pending_len(), 2);

        // Next scan: player 20's provisional detection was retracted, and player 10's name resolved
        let dets2 = vec![make_det(100, 10, "algo_a")];
        queue.sync_detections(
            &dets2,
            |id| if id == 10 { "ResolvedName".to_string() } else { id.to_string() },
            None,
            true,
        );
        assert_eq!(queue.pending_len(), 1);

        let mut sent = Vec::new();
        queue.flush_with(None, |m| { sent.push(m.to_string()); Ok(()) }, |_| {}, |_| {}, || {});
        assert_eq!(sent, vec!["[Analyser] ResolvedName flagged for algo_a"]);
    }

    #[test]
    fn toggling_party_alerts_and_ignore_recorder_behaves_cleanly() {
        let mut queue = PartyAlertQueue::default();
        let dets = vec![
            make_det(100, 42, "algo_a"),
            make_det(120, 99, "algo_b"),
        ];
        let name_of = |id: u64| format!("P{id}");

        // Alerts disabled: seen is updated, pending stays empty, notified is NOT poisoned
        queue.sync_detections(&dets, name_of, None, false);
        assert_eq!(queue.pending_len(), 0);

        // Enabling alerts later allows active detections to be queued
        queue.sync_detections(&dets, name_of, None, true);
        assert_eq!(queue.pending_len(), 2);

        // Enabling ignore_recorder drops queued alert for recorder (player 42)
        queue.drop_ignored(Some(42));
        assert_eq!(queue.pending_len(), 1);

        let mut sent = Vec::new();
        queue.flush_with(Some(42), |m| { sent.push(m.to_string()); Ok(()) }, |_| {}, |_| {}, || {});
        assert_eq!(sent, vec!["[Analyser] P99 flagged for algo_b"]);
    }

    #[test]
    fn flush_party_lines_preserves_unsent_lines_on_error() {
        let mut lines: VecDeque<String> = vec![
            "[Analyser] Votekick: A -> B".to_string(),
            "[Analyser] Yes (1): A".to_string(),
            "[Analyser] No (1): B".to_string(),
        ]
        .into();

        let mut attempts = 0usize;
        let mut delivered = Vec::new();
        let count1 = flush_party_lines_with(
            &mut lines,
            |line| {
                attempts += 1;
                if attempts == 2 {
                    Err("disconnected".to_string())
                } else {
                    delivered.push(line.to_string());
                    Ok(())
                }
            },
            |_| {},
            |_| {},
            || {},
        );
        assert_eq!(count1, 1);
        assert_eq!(lines.len(), 2);

        let count2 = flush_party_lines_with(
            &mut lines,
            |line| {
                delivered.push(line.to_string());
                Ok(())
            },
            |_| {},
            |_| {},
            || {},
        );
        assert_eq!(count2, 2);
        assert!(lines.is_empty());
        assert_eq!(
            delivered,
            vec![
                "[Analyser] Votekick: A -> B",
                "[Analyser] Yes (1): A",
                "[Analyser] No (1): B",
            ]
        );
    }

    fn write_demo_header(path: &Path, finished: bool) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut header = vec![0u8; 1100];
        header[..8].copy_from_slice(b"HL2DEMO\0");
        if finished {
            header[1060..1064].copy_from_slice(&4000i32.to_le_bytes());
            header[1064..1068].copy_from_slice(&3900i32.to_le_bytes());
        }
        std::fs::write(path, &header).unwrap();
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "demo_analysis_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn console_demo_tracker_handles_invalid_utf8_without_overshooting_pos() {
        use std::io::Write;

        let tf_dir = unique_temp_dir("console_utf8");
        let demo1 = tf_dir.join("demos").join("live1.dem");
        let demo2 = tf_dir.join("demos").join("live2.dem");
        write_demo_header(&demo1, false);
        write_demo_header(&demo2, false);

        let log_path = tf_dir.join("console.log");
        let mut initial = Vec::new();
        // Raw invalid UTF-8 bytes (e.g. non-UTF8 player names) expand 1 -> 3 bytes under from_utf8_lossy
        initial.extend_from_slice(b"Chat: \xff\xfe\x80\x81 invalid name\n");
        initial.extend_from_slice(b"Recording to demos\\live1.dem...\n");
        initial.extend_from_slice(b"More chat \xff\xff\xff\n");
        std::fs::write(&log_path, &initial).unwrap();

        let mut tracker = ConsoleDemoTracker::default();
        let found1 = tracker.poll(&tf_dir).expect("should detect live1.dem");
        assert!(same_demo_path(&found1, &demo1));
        // Cursor must match exact raw file length, never inflated by U+FFFD replacement chars
        assert_eq!(tracker.pos, Some(initial.len() as u64));

        // Append more invalid UTF-8 + completion + a brand new recording right after
        let mut f = std::fs::OpenOptions::new().append(true).open(&log_path).unwrap();
        let part2 = b"Player \xff\xfe killed Foo with scattergun.\nCompleted demo, 100 frames.\n";
        f.write_all(part2).unwrap();
        f.flush().unwrap();
        assert!(tracker.poll(&tf_dir).is_none());
        assert_eq!(tracker.pos, Some((initial.len() + part2.len()) as u64));

        // Next line must NOT be skipped due to cursor overshoot
        let part3 = b"Recording to demos\\live2.dem...\n";
        f.write_all(part3).unwrap();
        f.flush().unwrap();
        let found2 = tracker.poll(&tf_dir).expect("should detect live2.dem immediately");
        assert!(same_demo_path(&found2, &demo2));
        assert_eq!(tracker.pos, Some((initial.len() + part2.len() + part3.len()) as u64));

        let _ = std::fs::remove_dir_all(&tf_dir);
    }

    #[test]
    fn console_demo_tracker_backward_chunk_scan_finds_event_past_first_chunk() {
        let tf_dir = unique_temp_dir("console_chunks");
        let demo = tf_dir.join("demos").join("longmatch.dem");
        write_demo_header(&demo, false);

        let log_path = tf_dir.join("console.log");
        let mut bytes = Vec::with_capacity(1_500_000);
        bytes.extend_from_slice(b"Init line\nRecording to demos\\longmatch.dem...\n");
        // Pad > 1.2 MiB of noisy lines (including invalid UTF-8) after the recording line
        let noise = b"10/12/2026 - 01:55:17: \xff noisy console spam line for padding\n";
        while bytes.len() < 1_300_000 {
            bytes.extend_from_slice(noise);
        }
        std::fs::write(&log_path, &bytes).unwrap();

        let mut tracker = ConsoleDemoTracker::default();
        let found = tracker.poll(&tf_dir).expect("should find recording line in earlier chunk");
        assert!(same_demo_path(&found, &demo));
        assert_eq!(tracker.pos, Some(bytes.len() as u64));

        let _ = std::fs::remove_dir_all(&tf_dir);
    }

    #[test]
    fn find_recording_demo_in_dirs_finds_open_active_demo_among_many_finished() {
        use std::io::Write;

        let dir = unique_temp_dir("find_rec_open");
        for i in 0..50 {
            write_demo_header(&dir.join(format!("finished_{i:03}.dem")), true);
        }
        std::fs::write(dir.join("notes.txt"), b"ignore me").unwrap();
        std::fs::write(dir.join("too_small.dem"), b"HL2DEMO\0").unwrap();

        // Keep the active demo open for writing (simulating TF2 on Windows NTFS where
        // FindNextFileW may report stale len == 0 until the handle is closed).
        let active_path = dir.join("active_recording.dem");
        let mut active_file = {
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .share_mode(7)
                    .open(&active_path)
                    .unwrap()
            }
            #[cfg(not(windows))]
            {
                std::fs::File::create(&active_path).unwrap()
            }
        };
        let mut header = vec![0u8; 2048];
        header[..8].copy_from_slice(b"HL2DEMO\0");
        active_file.write_all(&header).unwrap();
        active_file.flush().unwrap();

        let found = find_recording_demo_in_dirs(&[dir.clone()], None)
            .expect("should detect actively open recording demo");
        assert!(same_demo_path(&found, &active_path));

        drop(active_file);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_demo_path_handles_separators_and_windows_case() {
        assert!(same_demo_path(
            Path::new(r"C:\Steam\tf\demos\a.dem"),
            Path::new(r"C:\Steam\tf\demos\a.dem")
        ));
        #[cfg(windows)]
        {
            assert!(same_demo_path(
                Path::new(r"D:\Steam\tf\demos/match.dem"),
                Path::new(r"d:\steam\tf\demos\MATCH.DEM")
            ));
            assert!(!same_demo_path(
                Path::new(r"D:\Steam\tf\demos\a.dem"),
                Path::new(r"D:\Steam\tf\demos\b.dem")
            ));
        }
    }

    #[test]
    fn death_tracker_waits_for_complete_newline() {
        use std::io::Write;

        let dir = unique_temp_dir("death_partial");
        let log_path = dir.join("console.log");
        std::fs::write(&log_path, b"").unwrap();
        let mut dt = DeathTracker::new(log_path.clone());

        let mut f = std::fs::OpenOptions::new().append(true).open(&log_path).unwrap();
        f.write_all(b"Enemy killed ").unwrap();
        f.flush().unwrap();
        assert!(!dt.check_death("Recorder"));

        f.write_all(b"Recorder with sniperrifle.\n").unwrap();
        f.flush().unwrap();
        assert!(dt.check_death("Recorder"));
        assert!(!dt.check_death("Recorder"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
