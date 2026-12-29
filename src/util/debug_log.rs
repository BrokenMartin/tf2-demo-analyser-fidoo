//! One diagnostic log per GUI launch. Active diagnostics still require --debug.
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const DEBUG_FLAG: &str = "--debug";
const PREFIX: &str = "demo_analysis_debug_";
const KEEP: usize = 10;
static DIAGNOSTICS: AtomicBool = AtomicBool::new(false);
pub fn diagnostics_enabled() -> bool {
    DIAGNOSTICS.load(Ordering::Relaxed)
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static FILE: Mutex<Option<File>> = Mutex::new(None);
static PATH: OnceLock<PathBuf> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();

/// Whether debug logging is on (cheap; checked by `debug_log!` before formatting anything).
#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Where the log is being written, once `init` has succeeded.
pub fn path() -> Option<&'static Path> {
    PATH.get().map(|p| p.as_path())
}

fn create_log(dir: &Path) -> std::io::Result<(PathBuf, File)> {
    std::fs::create_dir_all(dir)?;
    let now = chrono::Utc::now().format("%Y%m%d_%H%M%S_%9f").to_string();
    let (path, file) = (0..)
        .find_map(|i| {
            let path = dir.join(format!("{PREFIX}{now}_{}_{i:04}.log", std::process::id()));
            match File::create_new(&path) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                result => Some(result.map(|file| (path, file))),
            }
        })
        .unwrap()?;
    let mut previous = Vec::new();
    for entry in std::fs::read_dir(dir)?.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(stamp) = name
            .strip_prefix(PREFIX)
            .and_then(|s| s.strip_suffix(".log"))
        else {
            continue;
        };
        let parts: Vec<_> = stamp.split('_').collect();
        if parts.len() == 5
            && parts[0].len() == 8
            && parts[1].len() == 6
            && parts[2].len() == 9
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            && entry.path() != path
            && entry.file_type().is_ok_and(|t| t.is_file())
        {
            previous.push(entry.path());
        }
    }
    previous.sort_unstable_by(|a, b| b.cmp(a));
    for old in previous.into_iter().skip(KEEP - 1) {
        let _ = std::fs::remove_file(old);
    }
    Ok((path, file))
}

pub fn init(dir: &Path, diagnostics: bool) -> Result<PathBuf, String> {
    let (path, file) =
        create_log(dir).map_err(|e| format!("Cannot create a log in {}: {e}", dir.display()))?;
    *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
    let _ = PATH.set(path.clone());
    let _ = START.set(Instant::now());
    DIAGNOSTICS.store(diagnostics, Ordering::Relaxed);
    ENABLED.store(true, Ordering::Relaxed);
    Ok(path)
}

/// Writes one line; use `debug_log!` instead, which skips the formatting when logging is off.
pub fn write(args: std::fmt::Arguments) {
    if !enabled() {
        return;
    }
    let elapsed = START.get().map_or(0.0, |s| s.elapsed().as_secs_f64());
    let now = chrono::Local::now().format("%H:%M:%S%.3f");
    let thread = std::thread::current();
    let thread_name = thread.name().unwrap_or("unnamed");
    let mut guard = FILE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(file) = guard.as_mut() {
        let _ = writeln!(file, "[{now} +{elapsed:9.3}s] [{thread_name}] {args}");
        let _ = file.flush();
    }
}

/// Writes a line if the GUI log is open.
#[macro_export]
macro_rules! debug_log {
    ($($arg:tt)*) => {
        if $crate::util::debug_log::enabled() {
            $crate::util::debug_log::write(format_args!($($arg)*));
        }
    };
}

#[cfg(test)]
mod tests {
    #[test]
    fn keeps_ten_newest_session_logs_only() {
        let dir = std::env::temp_dir().join(format!(
            "tf2da_logs_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_millis()
        ));
        let mut paths = Vec::new();
        for _ in 0..13 {
            let (path, _) = super::create_log(&dir).unwrap();
            paths.push(path);
            std::fs::write(dir.join("demo_analysis_debug_custom.log"), "keep").unwrap();
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 11);
        assert!(paths[..3].iter().all(|p| !p.exists()));
        assert!(paths[3..].iter().all(|p| p.exists()));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
