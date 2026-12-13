//! Bulk lossless `.dem` / archive <-> `.dem.tfd` / `.dem` conversion for folders.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{bail, Context, Result};
pub use dem_compress::CompressMode;
use dem_compress::CompressOptions;

use crate::lib::general_settings::ThreadLimitSettings;
use crate::util::archive::{
    detect_archive_format, extract_all_demos_st, extract_demo_bytes, is_archive_path,
    is_bulk_scannable_file, ArchiveFormat,
};

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Parses a CLI/config mode name (`max`, `balanced`/`bal`, or `fast`).
pub fn parse_compress_mode(raw: &str) -> Result<CompressMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "max" => Ok(CompressMode::Max),
        "balanced" | "bal" => Ok(CompressMode::Balanced),
        "fast" => Ok(CompressMode::Fast),
        other => bail!("Invalid compression mode '{}' (expected max, balanced, or fast)", other),
    }
}

/// Returns the canonical lowercase name of a [`CompressMode`].
pub fn compress_mode_name(mode: CompressMode) -> &'static str {
    match mode {
        CompressMode::Max => "max",
        CompressMode::Balanced => "balanced",
        CompressMode::Fast => "fast",
    }
}

/// Live counters shared between a running [`run_bulk_compress`] pass and the GUI/CLI caller.
#[derive(Default)]
pub struct BulkCompressProgress {
    pub total_files: AtomicUsize,
    pub done_files: AtomicUsize,
    pub compressed_files: AtomicUsize,
    pub demos_written: AtomicUsize,
    pub skipped_already_tfd: AtomicUsize,
    pub skipped_empty_archives: AtomicUsize,
    pub failed_files: AtomicUsize,
    pub input_bytes: AtomicU64,
    pub raw_bytes: AtomicU64,
    pub output_bytes: AtomicU64,
    pub finished: AtomicBool,
    pub cancel: AtomicBool,
    pub error: Mutex<Option<String>>,
    pub failures: Mutex<Vec<String>>,
}

/// Per-file completion event emitted in worker completion order.
pub struct FileCompressEvent {
    pub index: usize,
    pub total: usize,
    pub source_name: String,
    pub demos_written: usize,
    pub input_bytes: u64,
    pub raw_bytes: u64,
    pub output_bytes: u64,
    pub skipped_empty: bool,
    pub error: Option<String>,
}

struct TempGuard(Vec<PathBuf>);

impl Drop for TempGuard {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = fs::remove_file(p);
        }
    }
}

enum WorkerOutcome {
    Compressed {
        demos_written: usize,
        input_bytes: u64,
        raw_bytes: u64,
        output_bytes: u64,
    },
    SkippedEmpty,
    Cancelled,
    Failed(String),
}

fn is_bulk_temp_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| {
            let lower = n.to_ascii_lowercase();
            lower.ends_with(".tfd.tmp") || lower.ends_with(".dem.tmp")
        })
}

fn split_demo_stem(demo_name: &str) -> String {
    let lower = demo_name.to_ascii_lowercase();
    if lower.ends_with(".dem") && demo_name.len() > 4 {
        demo_name[..demo_name.len() - 4].to_string()
    } else if let Some(dot) = demo_name.rfind('.') {
        if dot > 0 {
            demo_name[..dot].to_string()
        } else {
            demo_name.to_string()
        }
    } else {
        demo_name.to_string()
    }
}

fn reserve_target_path_with_ext(
    dir: &Path,
    reserved: &Mutex<HashSet<String>>,
    demo_name: &str,
    ext: &str,
) -> PathBuf {
    let stem = split_demo_stem(demo_name);
    let mut guard = reserved.lock().unwrap_or_else(|e| e.into_inner());
    let mut suffix_idx = 0usize;
    loop {
        let candidate_name = if suffix_idx == 0 {
            format!("{stem}{ext}")
        } else {
            format!("{stem}_{suffix_idx}{ext}")
        };
        let key = candidate_name.to_ascii_lowercase();
        let candidate_path = dir.join(&candidate_name);
        if !guard.contains(&key) && !candidate_path.exists() {
            guard.insert(key);
            return candidate_path;
        }
        suffix_idx += 1;
    }
}

fn make_temp_path(dir: &Path, final_path: &Path, temp_ext: &str) -> PathBuf {
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let base = final_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("demo");
    dir.join(format!(".{base}.{pid}.{seq}.{temp_ext}"))
}

fn compress_single_source_unguarded(
    dir: &Path,
    src_path: &Path,
    mode: CompressMode,
    single_worker: bool,
    reserved: &Mutex<HashSet<String>>,
    cancel: &AtomicBool,
) -> Result<WorkerOutcome> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(WorkerOutcome::Cancelled);
    }

    let input_bytes = fs::metadata(src_path)
        .with_context(|| format!("Failed to stat '{}'", src_path.display()))?
        .len();

    let demos: Vec<(String, Vec<u8>)> = if is_archive_path(src_path) {
        let extracted = extract_all_demos_st(src_path)?;
        if extracted.is_empty() {
            return Ok(WorkerOutcome::SkippedEmpty);
        }
        extracted
            .into_iter()
            .map(|(entry, bytes)| (entry.file_name, bytes))
            .collect()
    } else {
        let raw = fs::read(src_path)
            .with_context(|| format!("Failed to read '{}'", src_path.display()))?;
        let name = src_path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_else(|| "demo.dem".to_string());
        vec![(name, raw)]
    };

    let opts = CompressOptions {
        mode,
        parallel: single_worker,
        ..Default::default()
    };

    let mut temp_guard = TempGuard(Vec::with_capacity(demos.len()));
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(demos.len());
    let mut raw_bytes_sum = 0u64;
    let mut output_bytes_sum = 0u64;

    for (demo_name, raw_bytes) in demos {
        if cancel.load(Ordering::Relaxed) {
            return Ok(WorkerOutcome::Cancelled);
        }

        let compressed = dem_compress::compress_with_options(&raw_bytes, &opts)
            .with_context(|| format!("Compression failed for '{}'", demo_name))?;

        // Mandatory lossless roundtrip verification before writing or deleting anything.
        let verified = dem_compress::decompress(&compressed)
            .with_context(|| format!("Roundtrip verification decompression failed for '{}'", demo_name))?;
        if verified != raw_bytes {
            bail!("Roundtrip verification byte mismatch for '{}'", demo_name);
        }

        let final_path = reserve_target_path_with_ext(dir, reserved, &demo_name, ".dem.tfd");
        let tmp_path = make_temp_path(dir, &final_path, "tfd.tmp");
        fs::write(&tmp_path, &compressed)
            .with_context(|| format!("Failed to write temp file '{}'", tmp_path.display()))?;

        raw_bytes_sum += raw_bytes.len() as u64;
        output_bytes_sum += compressed.len() as u64;
        temp_guard.0.push(tmp_path.clone());
        staged.push((tmp_path, final_path));
    }

    let mut renamed: Vec<PathBuf> = Vec::with_capacity(staged.len());
    for (tmp_path, final_path) in &staged {
        if let Err(err) = fs::rename(tmp_path, final_path) {
            for done_final in &renamed {
                let _ = fs::remove_file(done_final);
            }
            return Err(err).with_context(|| {
                format!(
                    "Failed to rename '{}' -> '{}'",
                    tmp_path.display(),
                    final_path.display()
                )
            });
        }
        renamed.push(final_path.clone());
    }

    fs::remove_file(src_path)
        .with_context(|| format!("Failed to remove original '{}'", src_path.display()))?;

    Ok(WorkerOutcome::Compressed {
        demos_written: renamed.len(),
        input_bytes,
        raw_bytes: raw_bytes_sum,
        output_bytes: output_bytes_sum,
    })
}

fn compress_single_source(
    dir: &Path,
    src_path: &Path,
    mode: CompressMode,
    single_worker: bool,
    reserved: &Mutex<HashSet<String>>,
    cancel: &AtomicBool,
) -> WorkerOutcome {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compress_single_source_unguarded(dir, src_path, mode, single_worker, reserved, cancel)
    }));
    match res {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(e)) => WorkerOutcome::Failed(format!("{e:#}")),
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            WorkerOutcome::Failed(format!("compression panicked: {msg}"))
        }
    }
}

/// Discovers `.dem` and supported archive files in `dir` (non-recursive) and recompresses them
/// to `.dem.tfd` at `mode`, replacing originals in place only after roundtrip verification.
pub fn run_bulk_compress(
    dir: &Path,
    mode: CompressMode,
    max_threads: Option<usize>,
    progress: &BulkCompressProgress,
    mut on_file: impl FnMut(FileCompressEvent),
) {
    let finish_err = |msg: String| {
        *progress.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
        progress.finished.store(true, Ordering::Relaxed);
    };

    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            finish_err(format!("Cannot read '{}': {e}", dir.display()));
            return;
        }
    };

    let mut reserved_names = HashSet::new();
    let mut work_files = Vec::new();

    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if !path.is_file() || is_bulk_temp_file(&path) {
            continue;
        }
        if detect_archive_format(&path) == Some(ArchiveFormat::Tfd) {
            progress.skipped_already_tfd.fetch_add(1, Ordering::Relaxed);
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                reserved_names.insert(name.to_ascii_lowercase());
            }
        } else if is_bulk_scannable_file(&path) {
            work_files.push(path);
        }
    }

    work_files.sort();
    let total = work_files.len();
    progress.total_files.store(total, Ordering::Relaxed);

    if total == 0 {
        if progress.skipped_already_tfd.load(Ordering::Relaxed) == 0 {
            finish_err(format!(
                "No .dem or archive files found directly in '{}'",
                dir.display()
            ));
            return;
        }
        progress.finished.store(true, Ordering::Relaxed);
        return;
    }

    let threads = ThreadLimitSettings::resolve_max_threads(max_threads)
        .min(total)
        .max(1);
    let single_worker = threads == 1;
    let next_file = AtomicUsize::new(0);
    let reserved = Mutex::new(reserved_names);

    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..threads {
            let tx = tx.clone();
            let work_files = &work_files;
            let next_file = &next_file;
            let reserved = &reserved;
            let cancel = &progress.cancel;
            s.spawn(move || loop {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let index = next_file.fetch_add(1, Ordering::Relaxed);
                let Some(src_path) = work_files.get(index) else {
                    break;
                };
                let outcome = compress_single_source(
                    dir,
                    src_path,
                    mode,
                    single_worker,
                    reserved,
                    cancel,
                );
                if tx.send((index, outcome)).is_err() {
                    break;
                }
            });
        }
        drop(tx);

        for (index, outcome) in rx {
            let source_name = work_files[index]
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".to_string());
            match outcome {
                WorkerOutcome::Cancelled => continue,
                WorkerOutcome::SkippedEmpty => {
                    progress.skipped_empty_archives.fetch_add(1, Ordering::Relaxed);
                    progress.done_files.fetch_add(1, Ordering::Relaxed);
                    on_file(FileCompressEvent {
                        index,
                        total,
                        source_name,
                        demos_written: 0,
                        input_bytes: 0,
                        raw_bytes: 0,
                        output_bytes: 0,
                        skipped_empty: true,
                        error: None,
                    });
                }
                WorkerOutcome::Compressed {
                    demos_written,
                    input_bytes,
                    raw_bytes,
                    output_bytes,
                } => {
                    progress.compressed_files.fetch_add(1, Ordering::Relaxed);
                    progress.demos_written.fetch_add(demos_written, Ordering::Relaxed);
                    progress.input_bytes.fetch_add(input_bytes, Ordering::Relaxed);
                    progress.raw_bytes.fetch_add(raw_bytes, Ordering::Relaxed);
                    progress.output_bytes.fetch_add(output_bytes, Ordering::Relaxed);
                    progress.done_files.fetch_add(1, Ordering::Relaxed);
                    on_file(FileCompressEvent {
                        index,
                        total,
                        source_name,
                        demos_written,
                        input_bytes,
                        raw_bytes,
                        output_bytes,
                        skipped_empty: false,
                        error: None,
                    });
                }
                WorkerOutcome::Failed(err) => {
                    progress.failed_files.fetch_add(1, Ordering::Relaxed);
                    progress
                        .failures
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(format!("{source_name}: {err}"));
                    progress.done_files.fetch_add(1, Ordering::Relaxed);
                    on_file(FileCompressEvent {
                        index,
                        total,
                        source_name,
                        demos_written: 0,
                        input_bytes: 0,
                        raw_bytes: 0,
                        output_bytes: 0,
                        skipped_empty: false,
                        error: Some(err),
                    });
                }
            }
        }
    });

    progress.finished.store(true, Ordering::Relaxed);
}

/// Live counters shared between a running [`run_bulk_decompress`] pass and the GUI/CLI caller.
#[derive(Default)]
pub struct BulkDecompressProgress {
    pub total_files: AtomicUsize,
    pub done_files: AtomicUsize,
    pub decompressed_files: AtomicUsize,
    pub demos_written: AtomicUsize,
    pub skipped_already_dem: AtomicUsize,
    pub skipped_empty_archives: AtomicUsize,
    pub failed_files: AtomicUsize,
    pub input_bytes: AtomicU64,
    pub output_bytes: AtomicU64,
    pub finished: AtomicBool,
    pub cancel: AtomicBool,
    pub error: Mutex<Option<String>>,
    pub failures: Mutex<Vec<String>>,
}

/// Per-file completion event emitted in worker completion order during bulk decompression.
pub struct FileDecompressEvent {
    pub index: usize,
    pub total: usize,
    pub source_name: String,
    pub demos_written: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub skipped_empty: bool,
    pub error: Option<String>,
}

enum DecompressOutcome {
    Decompressed {
        demos_written: usize,
        input_bytes: u64,
        output_bytes: u64,
    },
    SkippedEmpty,
    Cancelled,
    Failed(String),
}

fn decompress_single_source_unguarded(
    dir: &Path,
    src_path: &Path,
    single_worker: bool,
    reserved: &Mutex<HashSet<String>>,
    cancel: &AtomicBool,
) -> Result<DecompressOutcome> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(DecompressOutcome::Cancelled);
    }

    let input_bytes = fs::metadata(src_path)
        .with_context(|| format!("Failed to stat '{}'", src_path.display()))?
        .len();

    let demos = if single_worker
        && matches!(
            detect_archive_format(src_path),
            Some(ArchiveFormat::Tfd | ArchiveFormat::Dkca)
        )
    {
        vec![extract_demo_bytes(src_path, 0)?]
    } else {
        extract_all_demos_st(src_path)?
    };
    if demos.is_empty() {
        return Ok(DecompressOutcome::SkippedEmpty);
    }

    let mut temp_guard = TempGuard(Vec::with_capacity(demos.len()));
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(demos.len());
    let mut output_bytes_sum = 0u64;

    for (entry, raw_bytes) in demos {
        if cancel.load(Ordering::Relaxed) {
            return Ok(DecompressOutcome::Cancelled);
        }

        let final_path = reserve_target_path_with_ext(dir, reserved, &entry.file_name, ".dem");
        let tmp_path = make_temp_path(dir, &final_path, "dem.tmp");
        fs::write(&tmp_path, &raw_bytes)
            .with_context(|| format!("Failed to write temp file '{}'", tmp_path.display()))?;

        output_bytes_sum += raw_bytes.len() as u64;
        temp_guard.0.push(tmp_path.clone());
        staged.push((tmp_path, final_path));
    }

    let mut renamed: Vec<PathBuf> = Vec::with_capacity(staged.len());
    for (tmp_path, final_path) in &staged {
        if let Err(err) = fs::rename(tmp_path, final_path) {
            for done_final in &renamed {
                let _ = fs::remove_file(done_final);
            }
            return Err(err).with_context(|| {
                format!(
                    "Failed to rename '{}' -> '{}'",
                    tmp_path.display(),
                    final_path.display()
                )
            });
        }
        renamed.push(final_path.clone());
    }

    fs::remove_file(src_path)
        .with_context(|| format!("Failed to remove original '{}'", src_path.display()))?;

    Ok(DecompressOutcome::Decompressed {
        demos_written: renamed.len(),
        input_bytes,
        output_bytes: output_bytes_sum,
    })
}

fn decompress_single_source(
    dir: &Path,
    src_path: &Path,
    single_worker: bool,
    reserved: &Mutex<HashSet<String>>,
    cancel: &AtomicBool,
) -> DecompressOutcome {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decompress_single_source_unguarded(dir, src_path, single_worker, reserved, cancel)
    }));
    match res {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(e)) => DecompressOutcome::Failed(format!("{e:#}")),
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            DecompressOutcome::Failed(format!("decompression panicked: {msg}"))
        }
    }
}

/// Discovers `.tfd`/`.dem.tfd` and supported archive files in `dir` (non-recursive) and
/// extracts them to raw `.dem` files, replacing originals in place after writing succeeds.
pub fn run_bulk_decompress(
    dir: &Path,
    max_threads: Option<usize>,
    progress: &BulkDecompressProgress,
    mut on_file: impl FnMut(FileDecompressEvent),
) {
    let finish_err = |msg: String| {
        *progress.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
        progress.finished.store(true, Ordering::Relaxed);
    };

    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            finish_err(format!("Cannot read '{}': {e}", dir.display()));
            return;
        }
    };

    let mut reserved_names = HashSet::new();
    let mut work_files = Vec::new();

    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if !path.is_file() || is_bulk_temp_file(&path) {
            continue;
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("dem"))
        {
            progress.skipped_already_dem.fetch_add(1, Ordering::Relaxed);
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                reserved_names.insert(name.to_ascii_lowercase());
            }
        } else if is_bulk_scannable_file(&path) {
            work_files.push(path);
        }
    }

    work_files.sort();
    let total = work_files.len();
    progress.total_files.store(total, Ordering::Relaxed);

    if total == 0 {
        if progress.skipped_already_dem.load(Ordering::Relaxed) == 0 {
            finish_err(format!(
                "No compressed demo or archive files found directly in '{}'",
                dir.display()
            ));
            return;
        }
        progress.finished.store(true, Ordering::Relaxed);
        return;
    }

    let threads = ThreadLimitSettings::resolve_max_threads(max_threads)
        .min(total)
        .max(1);
    let single_worker = threads == 1;
    let next_file = AtomicUsize::new(0);
    let reserved = Mutex::new(reserved_names);

    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..threads {
            let tx = tx.clone();
            let work_files = &work_files;
            let next_file = &next_file;
            let reserved = &reserved;
            let cancel = &progress.cancel;
            s.spawn(move || loop {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let index = next_file.fetch_add(1, Ordering::Relaxed);
                let Some(src_path) = work_files.get(index) else {
                    break;
                };
                let outcome =
                    decompress_single_source(dir, src_path, single_worker, reserved, cancel);
                if tx.send((index, outcome)).is_err() {
                    break;
                }
            });
        }
        drop(tx);

        for (index, outcome) in rx {
            let source_name = work_files[index]
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".to_string());
            match outcome {
                DecompressOutcome::Cancelled => continue,
                DecompressOutcome::SkippedEmpty => {
                    progress
                        .skipped_empty_archives
                        .fetch_add(1, Ordering::Relaxed);
                    progress.done_files.fetch_add(1, Ordering::Relaxed);
                    on_file(FileDecompressEvent {
                        index,
                        total,
                        source_name,
                        demos_written: 0,
                        input_bytes: 0,
                        output_bytes: 0,
                        skipped_empty: true,
                        error: None,
                    });
                }
                DecompressOutcome::Decompressed {
                    demos_written,
                    input_bytes,
                    output_bytes,
                } => {
                    progress.decompressed_files.fetch_add(1, Ordering::Relaxed);
                    progress
                        .demos_written
                        .fetch_add(demos_written, Ordering::Relaxed);
                    progress.input_bytes.fetch_add(input_bytes, Ordering::Relaxed);
                    progress
                        .output_bytes
                        .fetch_add(output_bytes, Ordering::Relaxed);
                    progress.done_files.fetch_add(1, Ordering::Relaxed);
                    on_file(FileDecompressEvent {
                        index,
                        total,
                        source_name,
                        demos_written,
                        input_bytes,
                        output_bytes,
                        skipped_empty: false,
                        error: None,
                    });
                }
                DecompressOutcome::Failed(err) => {
                    progress.failed_files.fetch_add(1, Ordering::Relaxed);
                    progress
                        .failures
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(format!("{source_name}: {err}"));
                    progress.done_files.fetch_add(1, Ordering::Relaxed);
                    on_file(FileDecompressEvent {
                        index,
                        total,
                        source_name,
                        demos_written: 0,
                        input_bytes: 0,
                        output_bytes: 0,
                        skipped_empty: false,
                        error: Some(err),
                    });
                }
            }
        }
    });

    progress.finished.store(true, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    fn mock_demo_bytes(tag: u8) -> Vec<u8> {
        let mut raw = vec![0u8; 1072];
        raw[0..8].copy_from_slice(b"HL2DEMO\0");
        raw[8..12].copy_from_slice(&4i32.to_le_bytes());
        raw[12..16].copy_from_slice(&24i32.to_le_bytes());
        for tick in 0..4i32 {
            raw.push(3);
            raw.extend_from_slice(&tick.to_le_bytes());
            raw.push(tag);
        }
        raw.push(7);
        raw
    }

    #[test]
    fn bulk_compress_recompresses_dem_zst_zip_and_skips_tfd_empty_non_demo() {
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tf2-bulk-compress-test-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();

        let demo_a = mock_demo_bytes(1);
        let demo_b = mock_demo_bytes(2);
        let demo_c = mock_demo_bytes(3);
        let demo_d = mock_demo_bytes(4);
        let existing_tfd_raw = mock_demo_bytes(5);

        // 1. Raw .dem
        let dem_path = dir.join("plain.dem");
        fs::write(&dem_path, &demo_a).unwrap();

        // 2. .dem.zst
        let zst_path = dir.join("packed.dem.zst");
        {
            let f = fs::File::create(&zst_path).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 3).unwrap();
            enc.write_all(&demo_b).unwrap();
            enc.finish().unwrap();
        }

        // 3. Multi-demo .zip (2 .dem + 1 .txt)
        let zip_path = dir.join("bundle.zip");
        {
            let f = fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default();
            zw.start_file("sub/inside1.dem", opts).unwrap();
            zw.write_all(&demo_c).unwrap();
            zw.start_file("inside2.dem", opts).unwrap();
            zw.write_all(&demo_d).unwrap();
            zw.start_file("readme.txt", opts).unwrap();
            zw.write_all(b"keep ignored").unwrap();
            zw.finish().unwrap();
        }

        // 4. Empty .zip (no .dem inside)
        let empty_zip_path = dir.join("empty.zip");
        {
            let f = fs::File::create(&empty_zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file("info.txt", SimpleFileOptions::default()).unwrap();
            zw.write_all(b"not a demo").unwrap();
            zw.finish().unwrap();
        }

        // 5. Already compressed .dem.tfd
        let existing_tfd_path = dir.join("already.dem.tfd");
        let existing_tfd_bytes = dem_compress::compress(&existing_tfd_raw).unwrap();
        fs::write(&existing_tfd_path, &existing_tfd_bytes).unwrap();

        // 6. Non-demo sidecar .jsonl
        let jsonl_path = dir.join("index.jsonl");
        fs::write(&jsonl_path, b"{\"ok\":true}\n").unwrap();

        for mode in [CompressMode::Fast, CompressMode::Balanced, CompressMode::Max] {
            assert_eq!(parse_compress_mode(compress_mode_name(mode)).unwrap(), mode);
        }

        let progress = BulkCompressProgress::default();
        run_bulk_compress(&dir, CompressMode::Max, Some(2), &progress, |_| {});

        assert!(progress.error.lock().unwrap().is_none());
        assert_eq!(progress.total_files.load(Ordering::Relaxed), 4);
        assert_eq!(progress.compressed_files.load(Ordering::Relaxed), 3);
        assert_eq!(progress.demos_written.load(Ordering::Relaxed), 4);
        assert_eq!(progress.skipped_already_tfd.load(Ordering::Relaxed), 1);
        assert_eq!(progress.skipped_empty_archives.load(Ordering::Relaxed), 1);
        assert_eq!(progress.failed_files.load(Ordering::Relaxed), 0);

        // Originals deleted on success
        assert!(!dem_path.exists());
        assert!(!zst_path.exists());
        assert!(!zip_path.exists());

        // Untouched files
        assert!(empty_zip_path.exists());
        assert_eq!(fs::read(&existing_tfd_path).unwrap(), existing_tfd_bytes);
        assert_eq!(fs::read(&jsonl_path).unwrap(), b"{\"ok\":true}\n");

        // All 4 outputs exist and roundtrip identically
        for (file, expected) in [
            ("plain.dem.tfd", &demo_a),
            ("packed.dem.tfd", &demo_b),
            ("inside1.dem.tfd", &demo_c),
            ("inside2.dem.tfd", &demo_d),
        ] {
            let p = dir.join(file);
            assert!(p.is_file(), "missing output {file}");
            let (_, decoded) = crate::util::archive::extract_demo_bytes_st(&p, 0).unwrap();
            assert_eq!(&decoded, expected, "byte mismatch for {file}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bulk_decompress_extracts_tfd_zst_zip_and_skips_dem_empty_non_demo() {
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tf2-bulk-decompress-test-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();

        let demo_a = mock_demo_bytes(11);
        let demo_b = mock_demo_bytes(12);
        let demo_c = mock_demo_bytes(13);
        let demo_d = mock_demo_bytes(14);
        let demo_e = mock_demo_bytes(15);
        let existing_dem_bytes = mock_demo_bytes(16);

        // 1. .dem.tfd
        let tfd_dem_path = dir.join("match1.dem.tfd");
        fs::write(&tfd_dem_path, dem_compress::compress(&demo_a).unwrap()).unwrap();

        // 2. .tfd
        let tfd_path = dir.join("match2.tfd");
        fs::write(&tfd_path, dem_compress::compress(&demo_b).unwrap()).unwrap();

        // 3. .dem.zst
        let zst_path = dir.join("packed.dem.zst");
        {
            let f = fs::File::create(&zst_path).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 3).unwrap();
            enc.write_all(&demo_c).unwrap();
            enc.finish().unwrap();
        }

        // 4. Multi-demo .zip (2 .dem + 1 .txt)
        let zip_path = dir.join("bundle.zip");
        {
            let f = fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default();
            zw.start_file("sub/inside1.dem", opts).unwrap();
            zw.write_all(&demo_d).unwrap();
            zw.start_file("inside2.dem", opts).unwrap();
            zw.write_all(&demo_e).unwrap();
            zw.start_file("readme.txt", opts).unwrap();
            zw.write_all(b"keep ignored").unwrap();
            zw.finish().unwrap();
        }

        // 5. Empty .zip (no .dem inside)
        let empty_zip_path = dir.join("empty.zip");
        {
            let f = fs::File::create(&empty_zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file("info.txt", SimpleFileOptions::default()).unwrap();
            zw.write_all(b"not a demo").unwrap();
            zw.finish().unwrap();
        }

        // 6. Existing raw .dem (also tests collision avoidance if an archive shares the name)
        let existing_dem_path = dir.join("already.dem");
        fs::write(&existing_dem_path, &existing_dem_bytes).unwrap();

        // 7. Non-demo sidecar .jsonl
        let jsonl_path = dir.join("index.jsonl");
        fs::write(&jsonl_path, b"{\"ok\":true}\n").unwrap();

        let progress = BulkDecompressProgress::default();
        run_bulk_decompress(&dir, Some(2), &progress, |_| {});

        assert!(progress.error.lock().unwrap().is_none());
        assert_eq!(progress.total_files.load(Ordering::Relaxed), 5);
        assert_eq!(progress.decompressed_files.load(Ordering::Relaxed), 4);
        assert_eq!(progress.demos_written.load(Ordering::Relaxed), 5);
        assert_eq!(progress.skipped_already_dem.load(Ordering::Relaxed), 1);
        assert_eq!(progress.skipped_empty_archives.load(Ordering::Relaxed), 1);
        assert_eq!(progress.failed_files.load(Ordering::Relaxed), 0);

        // Originals deleted on success
        assert!(!tfd_dem_path.exists());
        assert!(!tfd_path.exists());
        assert!(!zst_path.exists());
        assert!(!zip_path.exists());

        // Untouched files
        assert!(empty_zip_path.exists());
        assert_eq!(fs::read(&existing_dem_path).unwrap(), existing_dem_bytes);
        assert_eq!(fs::read(&jsonl_path).unwrap(), b"{\"ok\":true}\n");

        // All 5 outputs exist and match original bytes
        for (file, expected) in [
            ("match1.dem", &demo_a),
            ("match2.dem", &demo_b),
            ("packed.dem", &demo_c),
            ("inside1.dem", &demo_d),
            ("inside2.dem", &demo_e),
        ] {
            let p = dir.join(file);
            assert!(p.is_file(), "missing output {file}");
            assert_eq!(&fs::read(&p).unwrap(), expected, "byte mismatch for {file}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bulk_compress_and_decompress_support_dkca() {
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let base_dir = std::env::temp_dir().join(format!(
            "tf2-bulk-dkca-test-{}-{seq}",
            std::process::id()
        ));
        let compress_dir = base_dir.join("compress");
        let decompress_dir = base_dir.join("decompress");
        fs::create_dir_all(&compress_dir).unwrap();
        fs::create_dir_all(&decompress_dir).unwrap();

        let demo_a = mock_demo_bytes(21);
        let demo_b = mock_demo_bytes(22);
        let dkca_a = dkca::compress(&demo_a, 1);
        let dkca_b = dkca::compress(&demo_b, 1);

        // 1. Bulk compress recompresses .dem.dkca and .dkca into .dem.tfd
        let c_dem_dkca = compress_dir.join("alpha.dem.dkca");
        let c_short_dkca = compress_dir.join("beta.dkca");
        fs::write(&c_dem_dkca, &dkca_a).unwrap();
        fs::write(&c_short_dkca, &dkca_b).unwrap();

        let compress_progress = BulkCompressProgress::default();
        run_bulk_compress(&compress_dir, CompressMode::Max, Some(2), &compress_progress, |_| {});

        assert!(compress_progress.error.lock().unwrap().is_none());
        assert_eq!(compress_progress.total_files.load(Ordering::Relaxed), 2);
        assert_eq!(compress_progress.compressed_files.load(Ordering::Relaxed), 2);
        assert_eq!(compress_progress.demos_written.load(Ordering::Relaxed), 2);
        assert_eq!(compress_progress.failed_files.load(Ordering::Relaxed), 0);
        assert!(!c_dem_dkca.exists());
        assert!(!c_short_dkca.exists());

        for (file, expected) in [("alpha.dem.tfd", &demo_a), ("beta.dem.tfd", &demo_b)] {
            let p = compress_dir.join(file);
            assert!(p.is_file(), "missing output {file}");
            let (_, decoded) = crate::util::archive::extract_demo_bytes_st(&p, 0).unwrap();
            assert_eq!(&decoded, expected, "byte mismatch for {file}");
        }

        // 2. Bulk decompress (single_worker = true to also exercise multi-thread dkca decode path)
        let d_dem_dkca = decompress_dir.join("gamma.dem.dkca");
        let d_short_dkca = decompress_dir.join("delta.dkca");
        fs::write(&d_dem_dkca, &dkca_a).unwrap();
        fs::write(&d_short_dkca, &dkca_b).unwrap();

        let decompress_progress = BulkDecompressProgress::default();
        run_bulk_decompress(&decompress_dir, Some(1), &decompress_progress, |_| {});

        assert!(decompress_progress.error.lock().unwrap().is_none());
        assert_eq!(decompress_progress.total_files.load(Ordering::Relaxed), 2);
        assert_eq!(decompress_progress.decompressed_files.load(Ordering::Relaxed), 2);
        assert_eq!(decompress_progress.demos_written.load(Ordering::Relaxed), 2);
        assert_eq!(decompress_progress.failed_files.load(Ordering::Relaxed), 0);
        assert!(!d_dem_dkca.exists());
        assert!(!d_short_dkca.exists());

        assert_eq!(fs::read(decompress_dir.join("gamma.dem")).unwrap(), demo_a);
        assert_eq!(fs::read(decompress_dir.join("delta.dem")).unwrap(), demo_b);

        let _ = fs::remove_dir_all(&base_dir);
    }
}
