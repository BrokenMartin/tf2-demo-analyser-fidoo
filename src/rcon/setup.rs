//! Automatic RCON setup helpers:
//! - 8-character alphanumeric RCON password generation
//! - `autoexec.cfg` resolution (`cfg/autoexec.cfg`, plus `cfg/overrides/autoexec.cfg` when
//!   `cfg/overrides` exists for mastercomfig) and idempotent rewriting of `ip`, `hostport`,
//!   `rcon_password`, `net_start` at the end of the file (or above trailing `host_writeconfig`)
//! - Steam process check, active/recent account discovery, and surgical `-usercon` injection into
//!   `userdata/<account>/config/localconfig.vdf` for TF2 (app `440`).

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::rcon::scanner::{find_tf2_root_dir, local_steam_id};
use crate::util::helpers::get_steam_install_path;

const PASSWORD_ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const PASSWORD_LEN: usize = 8;
const STEAM_ID64_BASE: u64 = 76561197960265728;

/// Generates an 8-character random password containing only ASCII letters and digits.
pub fn generate_rcon_password() -> String {
    let mut password = String::with_capacity(PASSWORD_LEN);
    // 248 = 62 * 4: reject >= 248 to avoid modulo bias.
    let limit = (256 / PASSWORD_ALPHABET.len()) * PASSWORD_ALPHABET.len();

    let mut buf = [0u8; 32];
    while password.len() < PASSWORD_LEN {
        fill_random_bytes(&mut buf);
        for &b in &buf {
            if (b as usize) < limit {
                password.push(PASSWORD_ALPHABET[b as usize % PASSWORD_ALPHABET.len()] as char);
                if password.len() == PASSWORD_LEN {
                    break;
                }
            }
        }
    }
    password
}

fn fill_random_bytes(dest: &mut [u8]) {
    if try_os_random_bytes(dest) {
        return;
    }
    // Non-panicking fallback if OS RNG is unavailable.
    let mut counter = 0u64;
    for chunk in dest.chunks_mut(8) {
        counter = counter.wrapping_add(1);
        let mut hasher = RandomState::new().build_hasher();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        hasher.write_u128(nanos);
        hasher.write_u64(counter);
        let val = hasher.finish().to_le_bytes();
        chunk.copy_from_slice(&val[..chunk.len()]);
    }
}

#[cfg(windows)]
fn try_os_random_bytes(dest: &mut [u8]) -> bool {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut std::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    let Ok(len) = u32::try_from(dest.len()) else {
        return false;
    };
    // SAFETY: `dest` is valid for `len` writable bytes and `h_algorithm` is null with system RNG flag.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            dest.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    status == 0
}

#[cfg(not(windows))]
fn try_os_random_bytes(dest: &mut [u8]) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open("/dev/urandom") else {
        return false;
    };
    f.read_exact(dest).is_ok()
}

/// Resolves which `autoexec.cfg` file(s) to edit inside a TF2 `tf` folder:
/// always includes `cfg/autoexec.cfg`, and also includes `cfg/overrides/autoexec.cfg`
/// when `cfg/overrides` exists (mastercomfig).
pub fn resolve_autoexec_paths(tf_dir: &Path) -> Vec<PathBuf> {
    let cfg_dir = tf_dir.join("cfg");
    let mut paths = vec![cfg_dir.join("autoexec.cfg")];
    let overrides_dir = cfg_dir.join("overrides");
    if overrides_dir.is_dir() {
        paths.push(overrides_dir.join("autoexec.cfg"));
    }
    paths
}

fn is_managed_rcon_command(cmd: &str) -> bool {
    cmd.eq_ignore_ascii_case("ip")
        || cmd.eq_ignore_ascii_case("hostport")
        || cmd.eq_ignore_ascii_case("rcon_password")
        || cmd.eq_ignore_ascii_case("net_start")
}

fn extract_cfg_command_name(statement: &str) -> &str {
    let s = statement.trim_start();
    if let Some(after_quote) = s.strip_prefix('"') {
        match after_quote.find('"') {
            Some(end) => &after_quote[..end],
            None => after_quote,
        }
    } else {
        s.split(char::is_whitespace).next().unwrap_or("")
    }
}

/// Splits a Source `.cfg` line into `(code, comment)` at the first unquoted `//`.
fn split_cfg_comment(line: &str) -> (&str, &str) {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return (&line[..i], &line[i..]);
        }
        i += 1;
    }
    (line, "")
}

/// Splits a `.cfg` code segment on unquoted `;` characters.
fn split_cfg_statements(code: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = code.as_bytes();
    let mut in_quotes = false;
    let mut start = 0;
    for i in 0..bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && bytes[i] == b';' {
            out.push(&code[start..i]);
            start = i + 1;
        }
    }
    out.push(&code[start..]);
    out
}

/// Removes any `ip`, `hostport`, `rcon_password`, or `net_start` statements from a line.
/// Returns `None` if the entire line consisted only of those commands (plus optional trailing comment).
fn strip_rcon_commands_from_line(line: &str) -> Option<String> {
    let (code, comment) = split_cfg_comment(line);
    if code.trim().is_empty() {
        return Some(line.to_string());
    }

    let statements = split_cfg_statements(code);
    let mut kept = Vec::new();
    let mut removed_any = false;

    for stmt in statements {
        let trimmed = stmt.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cmd = extract_cfg_command_name(trimmed);
        if is_managed_rcon_command(cmd) {
            removed_any = true;
        } else {
            kept.push(trimmed);
        }
    }

    if !removed_any {
        return Some(line.to_string());
    }
    if kept.is_empty() {
        return None;
    }

    let mut rebuilt = kept.join("; ");
    if !comment.is_empty() {
        rebuilt.push(' ');
        rebuilt.push_str(comment);
    }
    Some(rebuilt)
}

/// Rewrites `autoexec.cfg` contents so any existing `ip`, `hostport`, `rcon_password`, and
/// `net_start` commands are removed and the 4 required commands appear at the end of the file
/// (or immediately above `host_writeconfig` when `host_writeconfig` is the final command).
pub fn update_autoexec_content(existing: &str, port: i32, password: &str) -> String {
    let content = existing.strip_prefix('\u{feff}').unwrap_or(existing);
    let eol = if content.contains("\r\n") || (content.is_empty() && cfg!(windows)) {
        "\r\n"
    } else {
        "\n"
    };

    let mut lines: Vec<String> = Vec::new();
    for line in content.lines() {
        if let Some(kept) = strip_rcon_commands_from_line(line) {
            lines.push(kept);
        }
    }

    while lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
    }

    let rcon_lines = [
        "ip 0.0.0.0".to_string(),
        format!("hostport {port}"),
        format!("rcon_password \"{password}\""),
        "net_start".to_string(),
    ];

    let mut inserted_above_writeconfig = false;
    if let Some(idx) = lines
        .iter()
        .rposition(|l| !split_cfg_comment(l).0.trim().is_empty())
    {
        let line_copy = lines[idx].clone();
        let (code, comment) = split_cfg_comment(&line_copy);
        let stmts: Vec<&str> = split_cfg_statements(code)
            .into_iter()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if stmts
            .last()
            .is_some_and(|s| extract_cfg_command_name(s).eq_ignore_ascii_case("host_writeconfig"))
        {
            if stmts.len() == 1 {
                lines.splice(idx..idx, rcon_lines.clone());
            } else {
                let prefix = stmts[..stmts.len() - 1].join("; ");
                let mut writecfg_line = stmts[stmts.len() - 1].to_string();
                if !comment.is_empty() {
                    writecfg_line.push(' ');
                    writecfg_line.push_str(comment);
                }
                lines[idx] = prefix;
                lines.splice(
                    (idx + 1)..(idx + 1),
                    rcon_lines
                        .iter()
                        .cloned()
                        .chain(std::iter::once(writecfg_line)),
                );
            }
            inserted_above_writeconfig = true;
        }
    }

    if !inserted_above_writeconfig {
        lines.extend(rcon_lines);
    }

    let mut out = lines.join(eol);
    out.push_str(eol);
    out
}

fn update_autoexec_file_at(path: &Path, port: i32, password: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    let existing = match std::fs::read(path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("Failed to read {}: {e}", path.display())),
    };
    let updated = update_autoexec_content(&existing, port, password);
    std::fs::write(path, updated.as_bytes())
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

/// Reads, updates, and writes `autoexec.cfg` inside `tf_dir` (and `cfg/overrides/autoexec.cfg`
/// as well when `cfg/overrides` exists).
pub fn update_autoexec_files(tf_dir: &Path, port: i32, password: &str) -> Result<Vec<PathBuf>, String> {
    let paths = resolve_autoexec_paths(tf_dir);
    for path in &paths {
        update_autoexec_file_at(path, port, password)?;
    }
    Ok(paths)
}

/// Checks whether the Steam client process is currently running.
#[cfg(windows)]
pub fn is_steam_running() -> bool {
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> isize;
        fn Process32FirstW(h_snapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(h_snapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    // SAFETY: standard Win32 toolhelp snapshot enumeration with properly initialized `dw_size` and closed handle.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snapshot == INVALID_HANDLE_VALUE || snapshot == 0 {
            return false;
        }
        let mut entry = ProcessEntry32W {
            dw_size: std::mem::size_of::<ProcessEntry32W>() as u32,
            cnt_usage: 0,
            th32_process_id: 0,
            th32_default_heap_id: 0,
            th32_module_id: 0,
            cnt_threads: 0,
            th32_parent_process_id: 0,
            pc_pri_class_base: 0,
            dw_flags: 0,
            sz_exe_file: [0; 260],
        };
        let mut found = false;
        if Process32FirstW(snapshot, &mut entry) != 0 {
            loop {
                let len = entry
                    .sz_exe_file
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(entry.sz_exe_file.len());
                let name = String::from_utf16_lossy(&entry.sz_exe_file[..len]);
                if name.eq_ignore_ascii_case("steam.exe") {
                    found = true;
                    break;
                }
                if Process32NextW(snapshot, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snapshot);
        found
    }
}

/// Checks whether the Steam client process is currently running.
#[cfg(not(windows))]
pub fn is_steam_running() -> bool {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) {
            if comm.trim().eq_ignore_ascii_case("steam") {
                return true;
            }
        }
    }
    false
}

/// Locates the Steam installation folder containing `userdata/`.
pub fn find_steam_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(p) = get_steam_install_path() {
        candidates.push(p);
    }
    #[cfg(windows)]
    {
        candidates.push(PathBuf::from(r"C:\Program Files (x86)\Steam"));
        candidates.push(PathBuf::from(r"C:\Program Files\Steam"));
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let home_p = Path::new(&home);
            candidates.push(home_p.join(".local/share/Steam"));
            candidates.push(home_p.join(".steam/steam"));
            candidates.push(home_p.join(".steam/root"));
            candidates.push(home_p.join("Library/Application Support/Steam"));
        }
    }
    candidates
        .into_iter()
        .find(|dir| dir.join("userdata").is_dir())
}

#[derive(Debug, Clone)]
enum VdfToken {
    Str {
        decoded: String,
        start: usize,
        end: usize,
    },
    OpenBrace,
    CloseBrace(usize),
}

/// Tokenizes Valve KeyValues (`.vdf`) text while recording exact byte spans for surgical edits.
fn tokenize_vdf(vdf: &str) -> Result<Vec<VdfToken>, String> {
    let mut tokens = Vec::new();
    let bytes = vdf.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'{' {
            tokens.push(VdfToken::OpenBrace);
            i += 1;
            continue;
        }
        if b == b'}' {
            tokens.push(VdfToken::CloseBrace(i));
            i += 1;
            continue;
        }
        if b == b'"' {
            let start = i;
            i += 1;
            let mut decoded = String::new();
            let mut seg_start = i;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    decoded.push_str(&vdf[seg_start..i]);
                    let esc = bytes[i + 1];
                    match esc {
                        b'"' => decoded.push('"'),
                        b'\\' => decoded.push('\\'),
                        b'n' => decoded.push('\n'),
                        b't' => decoded.push('\t'),
                        b'r' => decoded.push('\r'),
                        other => decoded.push(other as char),
                    }
                    i += 2;
                    seg_start = i;
                } else if bytes[i] == b'"' {
                    decoded.push_str(&vdf[seg_start..i]);
                    i += 1;
                    closed = true;
                    break;
                } else {
                    i += 1;
                }
            }
            if !closed {
                return Err("Unterminated quoted string in VDF file".to_string());
            }
            tokens.push(VdfToken::Str {
                decoded,
                start,
                end: i,
            });
            continue;
        }

        // Unquoted token fallback
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'{'
            && bytes[i] != b'}'
            && bytes[i] != b'"'
            && !(bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/')
        {
            i += 1;
        }
        tokens.push(VdfToken::Str {
            decoded: vdf[start..i].to_string(),
            start,
            end: i,
        });
    }

    Ok(tokens)
}

/// Parses `config/loginusers.vdf` to determine the most recently used 32-bit Steam account ID.
pub fn parse_most_recent_account_from_loginusers(vdf: &str) -> Option<u32> {
    let tokens = tokenize_vdf(vdf).ok()?;
    let mut stack: Vec<String> = Vec::new();
    let mut pending_key: Option<String> = None;

    struct AccountEntry {
        account_id: u32,
        most_recent: bool,
        timestamp: u64,
        order: usize,
    }

    let mut entries: Vec<AccountEntry> = Vec::new();
    let mut current_idx: Option<usize> = None;

    for token in tokens {
        match token {
            VdfToken::OpenBrace => {
                let key = pending_key.take().unwrap_or_default();
                stack.push(key);
                if stack.len() == 2 && stack[0].eq_ignore_ascii_case("users") {
                    if let Ok(sid64) = stack[1].parse::<u64>() {
                        if sid64 > STEAM_ID64_BASE {
                            if let Ok(account_id) = u32::try_from(sid64 - STEAM_ID64_BASE) {
                                let idx = entries.len();
                                entries.push(AccountEntry {
                                    account_id,
                                    most_recent: false,
                                    timestamp: 0,
                                    order: idx,
                                });
                                current_idx = Some(idx);
                            }
                        }
                    }
                }
            }
            VdfToken::CloseBrace(_) => {
                if stack.len() == 2 {
                    current_idx = None;
                }
                stack.pop();
                pending_key = None;
            }
            VdfToken::Str { decoded, .. } => {
                if let Some(key) = pending_key.take() {
                    if stack.len() == 2 {
                        if let Some(idx) = current_idx {
                            if key.eq_ignore_ascii_case("mostrecent") {
                                entries[idx].most_recent = decoded.trim() == "1";
                            } else if key.eq_ignore_ascii_case("timestamp") {
                                if let Ok(ts) = decoded.trim().parse::<u64>() {
                                    entries[idx].timestamp = ts;
                                }
                            }
                        }
                    }
                } else {
                    pending_key = Some(decoded);
                }
            }
        }
    }

    entries
        .into_iter()
        .max_by_key(|e| (e.most_recent, e.timestamp, std::cmp::Reverse(e.order)))
        .map(|e| e.account_id)
}

/// Resolves which `userdata/<account>/config/localconfig.vdf` file(s) to update.
/// Prefers the active logged-in Steam account, then the most recent account in `loginusers.vdf`,
/// and finally falls back to all valid accounts in `userdata/`.
pub fn find_target_localconfig_paths(steam_dir: &Path) -> Vec<PathBuf> {
    let userdata = steam_dir.join("userdata");

    if let Some(sid) = local_steam_id() {
        if sid > STEAM_ID64_BASE {
            let account_id = sid - STEAM_ID64_BASE;
            let cfg = userdata
                .join(account_id.to_string())
                .join("config")
                .join("localconfig.vdf");
            if cfg.is_file() {
                return vec![cfg];
            }
        }
    }

    let loginusers = steam_dir.join("config").join("loginusers.vdf");
    if let Ok(bytes) = std::fs::read(&loginusers) {
        let text = String::from_utf8_lossy(&bytes);
        if let Some(account_id) = parse_most_recent_account_from_loginusers(&text) {
            let cfg = userdata
                .join(account_id.to_string())
                .join("config")
                .join("localconfig.vdf");
            if cfg.is_file() {
                return vec![cfg];
            }
        }
    }

    let mut paths = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&userdata) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if entry.file_name().to_string_lossy() == "0" {
                continue;
            }
            let cfg = path.join("config").join("localconfig.vdf");
            if cfg.is_file() {
                paths.push(cfg);
            }
        }
    }
    paths.sort();
    paths
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchOptionsUpdate {
    Added(String),
    AlreadyPresent,
}

fn stack_matches_path(stack: &[String], expected: &[&str]) -> bool {
    stack.len() == expected.len()
        && stack
            .iter()
            .zip(expected.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

fn has_usercon_flag(options: &str) -> bool {
    options
        .split_whitespace()
        .any(|tok| tok.eq_ignore_ascii_case("-usercon"))
}

fn ensure_usercon_in_vdf_inner(vdf: &str) -> Result<LaunchOptionsUpdate, String> {
    const APPS_PATH: &[&str] = &["userlocalconfigstore", "software", "valve", "steam", "apps"];
    const APP_440_PATH: &[&str] = &[
        "userlocalconfigstore",
        "software",
        "valve",
        "steam",
        "apps",
        "440",
    ];

    let tokens = tokenize_vdf(vdf)?;
    let mut stack: Vec<String> = Vec::new();
    let mut pending_key: Option<String> = None;

    let mut apps_close_pos: Option<usize> = None;
    let mut app440_close_pos: Option<usize> = None;
    let mut launch_options_span: Option<(usize, usize, String)> = None;

    for token in tokens {
        match token {
            VdfToken::OpenBrace => {
                let key = pending_key.take().unwrap_or_default();
                stack.push(key);
            }
            VdfToken::CloseBrace(pos) => {
                if app440_close_pos.is_none() && stack_matches_path(&stack, APP_440_PATH) {
                    app440_close_pos = Some(pos);
                } else if apps_close_pos.is_none() && stack_matches_path(&stack, APPS_PATH) {
                    apps_close_pos = Some(pos);
                }
                stack.pop();
                pending_key = None;
            }
            VdfToken::Str {
                decoded,
                start,
                end,
            } => {
                if let Some(key) = pending_key.take() {
                    if launch_options_span.is_none()
                        && key.eq_ignore_ascii_case("launchoptions")
                        && stack_matches_path(&stack, APP_440_PATH)
                    {
                        launch_options_span = Some((start, end, decoded));
                    }
                } else {
                    pending_key = Some(decoded);
                }
            }
        }
    }

    if let Some((start, end, decoded)) = launch_options_span {
        if has_usercon_flag(&decoded) {
            return Ok(LaunchOptionsUpdate::AlreadyPresent);
        }
        let raw_token = &vdf[start..end];
        let mut out = String::with_capacity(vdf.len() + 12);
        out.push_str(&vdf[..start]);
        if raw_token.starts_with('"') && raw_token.ends_with('"') && raw_token.len() >= 2 {
            let inner = &raw_token[1..raw_token.len() - 1];
            let trimmed = inner.trim_end_matches([' ', '\t']);
            out.push('"');
            out.push_str(trimmed);
            if !trimmed.is_empty() {
                out.push(' ');
            }
            out.push_str("-usercon\"");
        } else {
            // Unquoted LaunchOptions value
            let trimmed = raw_token.trim_end_matches([' ', '\t']);
            out.push('"');
            out.push_str(trimmed);
            if !trimmed.is_empty() {
                out.push(' ');
            }
            out.push_str("-usercon\"");
        }
        out.push_str(&vdf[end..]);
        return Ok(LaunchOptionsUpdate::Added(out));
    }

    let eol = if vdf.contains("\r\n") { "\r\n" } else { "\n" };

    if let Some(close_pos) = app440_close_pos {
        let line_start = vdf[..close_pos].rfind('\n').map_or(0, |i| i + 1);
        let prefix = &vdf[line_start..close_pos];
        let mut out = String::with_capacity(vdf.len() + 48);
        if prefix.chars().all(|c| c == ' ' || c == '\t') {
            out.push_str(&vdf[..line_start]);
            out.push_str(prefix);
            out.push_str("\t\"LaunchOptions\"\t\t\"-usercon\"");
            out.push_str(eol);
            out.push_str(&vdf[line_start..]);
        } else {
            out.push_str(&vdf[..close_pos]);
            out.push_str(eol);
            out.push_str("\t\"LaunchOptions\"\t\t\"-usercon\"");
            out.push_str(eol);
            out.push_str(&vdf[close_pos..]);
        }
        return Ok(LaunchOptionsUpdate::Added(out));
    }

    if let Some(close_pos) = apps_close_pos {
        let line_start = vdf[..close_pos].rfind('\n').map_or(0, |i| i + 1);
        let prefix = &vdf[line_start..close_pos];
        let mut out = String::with_capacity(vdf.len() + 80);
        if prefix.chars().all(|c| c == ' ' || c == '\t') {
            out.push_str(&vdf[..line_start]);
            out.push_str(prefix);
            out.push_str("\t\"440\"");
            out.push_str(eol);
            out.push_str(prefix);
            out.push('\t');
            out.push('{');
            out.push_str(eol);
            out.push_str(prefix);
            out.push_str("\t\t\"LaunchOptions\"\t\t\"-usercon\"");
            out.push_str(eol);
            out.push_str(prefix);
            out.push_str("\t}");
            out.push_str(eol);
            out.push_str(&vdf[line_start..]);
        } else {
            out.push_str(&vdf[..close_pos]);
            out.push_str(eol);
            out.push_str("\t\"440\"");
            out.push_str(eol);
            out.push_str("\t{");
            out.push_str(eol);
            out.push_str("\t\t\"LaunchOptions\"\t\t\"-usercon\"");
            out.push_str(eol);
            out.push_str("\t}");
            out.push_str(eol);
            out.push_str(&vdf[close_pos..]);
        }
        return Ok(LaunchOptionsUpdate::Added(out));
    }

    Err("Could not find Steam apps section in localconfig.vdf".to_string())
}

/// Ensures `-usercon` is present in TF2's (`440`) `LaunchOptions` inside `localconfig.vdf`,
/// editing only `UserLocalConfigStore > Software > Valve > Steam > apps > 440`.
pub fn ensure_usercon_in_vdf(vdf: &str) -> Result<LaunchOptionsUpdate, String> {
    let result = ensure_usercon_in_vdf_inner(vdf)?;
    if let LaunchOptionsUpdate::Added(ref updated) = result {
        match ensure_usercon_in_vdf_inner(updated) {
            Ok(LaunchOptionsUpdate::AlreadyPresent) => {}
            _ => {
                return Err(
                    "Internal verification of updated localconfig.vdf failed; file was not modified"
                        .to_string(),
                )
            }
        }
    }
    Ok(result)
}

/// Returns `true` if any target `localconfig.vdf` needs `-usercon` added.
pub fn needs_steam_launch_options_edit() -> bool {
    let Some(steam_dir) = find_steam_dir() else {
        return false;
    };
    let targets = find_target_localconfig_paths(&steam_dir);
    for path in targets {
        if let Ok(bytes) = std::fs::read(&path) {
            let text = String::from_utf8_lossy(&bytes);
            if matches!(
                ensure_usercon_in_vdf(&text),
                Ok(LaunchOptionsUpdate::Added(_))
            ) {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchOptionsStatus {
    Added { files: usize, steam_was_running: bool },
    AlreadyPresent,
    Warning(String),
}

#[derive(Debug, Clone)]
pub struct AutoSetupReport {
    pub password: String,
    pub password_generated: bool,
    pub autoexec_paths: Vec<PathBuf>,
    pub launch_options: LaunchOptionsStatus,
}

impl AutoSetupReport {
    pub fn has_warning(&self) -> bool {
        matches!(
            self.launch_options,
            LaunchOptionsStatus::Warning(_)
                | LaunchOptionsStatus::Added {
                    steam_was_running: true,
                    ..
                }
        )
    }

    /// Concise human-readable status message (never contains the RCON password itself).
    pub fn summary(&self) -> String {
        let pw_part = if self.password_generated {
            "Generated and saved 8-character RCON password."
        } else {
            "Kept and saved existing RCON password."
        };
        let joined_paths = self
            .autoexec_paths
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(" and ");
        let cfg_part = format!("Updated {joined_paths}.");
        let steam_part = match &self.launch_options {
            LaunchOptionsStatus::Added {
                files,
                steam_was_running: true,
            } => format!(
                "Added -usercon to {files} localconfig.vdf file(s), but Steam was running and may overwrite it on exit — restart Steam or verify TF2 launch options."
            ),
            LaunchOptionsStatus::Added {
                files,
                steam_was_running: false,
            } => format!("Added -usercon to TF2 launch options ({files} account(s))."),
            LaunchOptionsStatus::AlreadyPresent => {
                "-usercon was already present in TF2 launch options.".to_string()
            }
            LaunchOptionsStatus::Warning(msg) => msg.clone(),
        };
        format!("{pw_part} {cfg_part} {steam_part}")
    }
}

/// Runs the full automatic RCON setup:
/// 1. Keeps `existing_password` if non-empty, otherwise generates an 8-char alphanumeric password.
/// 2. Resolves the TF2 `tf` folder (honoring `set_tf2_dir_override`) and updates `autoexec.cfg`.
/// 3. Appends `-usercon` to TF2 launch options in Steam's `localconfig.vdf` if missing.
pub fn run_auto_setup(
    existing_password: &str,
    port: i32,
    steam_was_running: bool,
) -> Result<AutoSetupReport, String> {
    let (password, password_generated) = if existing_password.trim().is_empty() {
        (generate_rcon_password(), true)
    } else {
        if existing_password.contains(['"', '\r', '\n']) {
            return Err(
                "RCON password cannot contain quotes or line breaks.".to_string(),
            );
        }
        (existing_password.to_string(), false)
    };

    let tf_dir = find_tf2_root_dir().ok_or_else(|| {
        "TF2 folder not found. Set the TF2 folder manually in General Settings and try again."
            .to_string()
    })?;

    let autoexec_paths = update_autoexec_files(&tf_dir, port, &password)?;

    let launch_options = match find_steam_dir() {
        None => LaunchOptionsStatus::Warning(
            "Steam folder not found; add -usercon to TF2 launch options manually.".to_string(),
        ),
        Some(steam_dir) => {
            let targets = find_target_localconfig_paths(&steam_dir);
            if targets.is_empty() {
                LaunchOptionsStatus::Warning(
                    "No Steam localconfig.vdf found; add -usercon to TF2 launch options manually."
                        .to_string(),
                )
            } else {
                let mut added_files = 0usize;
                let mut already_present = 0usize;
                let mut errors = Vec::new();

                for path in targets {
                    match std::fs::read(&path) {
                        Ok(bytes) => {
                            let text = String::from_utf8_lossy(&bytes).into_owned();
                            match ensure_usercon_in_vdf(&text) {
                                Ok(LaunchOptionsUpdate::Added(updated)) => {
                                    if let Err(e) = std::fs::write(&path, updated.as_bytes()) {
                                        errors.push(format!("{}: {e}", path.display()));
                                    } else {
                                        added_files += 1;
                                    }
                                }
                                Ok(LaunchOptionsUpdate::AlreadyPresent) => {
                                    already_present += 1;
                                }
                                Err(e) => errors.push(format!("{}: {e}", path.display())),
                            }
                        }
                        Err(e) => errors.push(format!("{}: {e}", path.display())),
                    }
                }

                if !errors.is_empty() {
                    LaunchOptionsStatus::Warning(format!(
                        "Could not update Steam launch options ({}); add -usercon manually.",
                        errors.join("; ")
                    ))
                } else if added_files > 0 {
                    LaunchOptionsStatus::Added {
                        files: added_files,
                        steam_was_running,
                    }
                } else if already_present > 0 {
                    LaunchOptionsStatus::AlreadyPresent
                } else {
                    LaunchOptionsStatus::Warning(
                        "No Steam localconfig.vdf updated; add -usercon manually.".to_string(),
                    )
                }
            }
        }
    };

    Ok(AutoSetupReport {
        password,
        password_generated,
        autoexec_paths,
        launch_options,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(label: &str) -> TempDirGuard {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "demo_analysis_rcon_setup_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    #[test]
    fn password_is_8_alphanumeric_chars() {
        let p1 = generate_rcon_password();
        let p2 = generate_rcon_password();
        assert_eq!(p1.len(), 8);
        assert_eq!(p2.len(), 8);
        assert!(p1.chars().all(|c| c.is_ascii_alphanumeric()));
        assert!(p2.chars().all(|c| c.is_ascii_alphanumeric()));
        assert_ne!(p1, p2);
    }

    #[test]
    fn resolve_autoexec_writes_both_when_overrides_present() {
        let tmp = make_temp_dir("autoexec_path");
        let cfg = tmp.0.join("cfg");
        std::fs::create_dir_all(&cfg).unwrap();
        assert_eq!(resolve_autoexec_paths(&tmp.0), vec![cfg.join("autoexec.cfg")]);

        let overrides = cfg.join("overrides");
        std::fs::create_dir_all(&overrides).unwrap();
        assert_eq!(
            resolve_autoexec_paths(&tmp.0),
            vec![cfg.join("autoexec.cfg"), overrides.join("autoexec.cfg")]
        );

        std::fs::write(cfg.join("autoexec.cfg"), "cl_interp 0.03\n").unwrap();
        std::fs::write(
            overrides.join("autoexec.cfg"),
            "exec binds.cfg\nhost_writeconfig\n",
        )
        .unwrap();

        let written = update_autoexec_files(&tmp.0, 27015, "Ab12Cd34").unwrap();
        assert_eq!(written.len(), 2);

        let main_cfg = std::fs::read_to_string(cfg.join("autoexec.cfg")).unwrap();
        assert_eq!(
            main_cfg,
            "cl_interp 0.03\nip 0.0.0.0\nhostport 27015\nrcon_password \"Ab12Cd34\"\nnet_start\n"
        );

        let override_cfg = std::fs::read_to_string(overrides.join("autoexec.cfg")).unwrap();
        assert_eq!(
            override_cfg,
            "exec binds.cfg\nip 0.0.0.0\nhostport 27015\nrcon_password \"Ab12Cd34\"\nnet_start\nhost_writeconfig\n"
        );
    }

    #[test]
    fn autoexec_places_commands_above_trailing_host_writeconfig() {
        // Plain host_writeconfig at end + idempotent on second run
        let basic = "cl_interp 0.03\nhost_writeconfig\n";
        let out_basic = update_autoexec_content(basic, 27015, "Ab12Cd34");
        assert_eq!(
            out_basic,
            "cl_interp 0.03\nip 0.0.0.0\nhostport 27015\nrcon_password \"Ab12Cd34\"\nnet_start\nhost_writeconfig\n"
        );
        assert_eq!(update_autoexec_content(&out_basic, 27015, "Ab12Cd34"), out_basic);

        // Old commands after host_writeconfig are removed and re-placed above it
        let old_after = "cl_interp 0.03\nhost_writeconfig // save\n// trailing comment\n\nrcon_password \"old\"\nnet_start\n";
        let out_after = update_autoexec_content(old_after, 27020, "NewPass1");
        assert_eq!(
            out_after,
            "cl_interp 0.03\nip 0.0.0.0\nhostport 27020\nrcon_password \"NewPass1\"\nnet_start\nhost_writeconfig // save\n// trailing comment\n"
        );

        // Semicolon-chained line ending in host_writeconfig
        let chained = "echo loaded; host_writeconfig // keep\n";
        let out_chained = update_autoexec_content(chained, 27015, "Ab12Cd34");
        assert_eq!(
            out_chained,
            "echo loaded\nip 0.0.0.0\nhostport 27015\nrcon_password \"Ab12Cd34\"\nnet_start\nhost_writeconfig // keep\n"
        );

        // host_writeconfig in the middle or commented out -> append at end
        let middle = "host_writeconfig\necho after\n";
        assert_eq!(
            update_autoexec_content(middle, 27015, "Ab12Cd34"),
            "host_writeconfig\necho after\nip 0.0.0.0\nhostport 27015\nrcon_password \"Ab12Cd34\"\nnet_start\n"
        );
        let commented = "echo hi\n// host_writeconfig\n";
        assert_eq!(
            update_autoexec_content(commented, 27015, "Ab12Cd34"),
            "echo hi\n// host_writeconfig\nip 0.0.0.0\nhostport 27015\nrcon_password \"Ab12Cd34\"\nnet_start\n"
        );

        // File containing only host_writeconfig
        let only = "host_writeconfig\n";
        assert_eq!(
            update_autoexec_content(only, 27015, "Ab12Cd34"),
            "ip 0.0.0.0\nhostport 27015\nrcon_password \"Ab12Cd34\"\nnet_start\nhost_writeconfig\n"
        );
    }

    #[test]
    fn autoexec_empty_and_append() {
        let out = update_autoexec_content("", 27015, "Ab12Cd34");
        let eol = if cfg!(windows) { "\r\n" } else { "\n" };
        assert_eq!(
            out,
            format!("ip 0.0.0.0{eol}hostport 27015{eol}rcon_password \"Ab12Cd34\"{eol}net_start{eol}")
        );

        let existing = "cl_interp 0.03\nexec binds.cfg\n";
        let out2 = update_autoexec_content(existing, 27020, "Pass1234");
        assert_eq!(
            out2,
            "cl_interp 0.03\nexec binds.cfg\nip 0.0.0.0\nhostport 27020\nrcon_password \"Pass1234\"\nnet_start\n"
        );
    }

    #[test]
    fn autoexec_removes_old_commands_preserves_comments_and_quotes() {
        let existing = "\u{feff}// RCON setup comment\r\n\
            // rcon_password \"keep_commented\"\r\n\
            ip 127.0.0.1\r\n\
            cl_interp 0.03\r\n\
            HOSTPORT   27015 // inline comment\r\n\
            alias my_net \"ip 0.0.0.0; net_start\"\r\n\
            net_graph 1\r\n\
            rcon_address 1.2.3.4\r\n\
            cl_cmdrate 66; rcon_password \"oldpw\"; sv_lan 1 // keep rest\r\n\
            ip 0.0.0.0; hostport 27015; net_start\r\n\
            net_start\r\n\r\n";

        let updated = update_autoexec_content(existing, 27999, "NewPw888");
        let expected = "// RCON setup comment\r\n\
            // rcon_password \"keep_commented\"\r\n\
            cl_interp 0.03\r\n\
            alias my_net \"ip 0.0.0.0; net_start\"\r\n\
            net_graph 1\r\n\
            rcon_address 1.2.3.4\r\n\
            cl_cmdrate 66; sv_lan 1 // keep rest\r\n\
            ip 0.0.0.0\r\n\
            hostport 27999\r\n\
            rcon_password \"NewPw888\"\r\n\
            net_start\r\n";
        assert_eq!(updated, expected);

        // Idempotent on second pass
        assert_eq!(update_autoexec_content(&updated, 27999, "NewPw888"), expected);
    }

    #[test]
    fn vdf_appends_usercon_and_detects_existing() {
        let vdf = "\"UserLocalConfigStore\"\n{\n\t\"Software\"\n\t{\n\t\t\"Valve\"\n\t\t{\n\t\t\t\"Steam\"\n\t\t\t{\n\t\t\t\t\"apps\"\n\t\t\t\t{\n\t\t\t\t\t\"440\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"LaunchOptions\"\t\t\"-novid -vulkan +exec \\\"cfg/autoexec\\\"\"\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t}\n}\n";
        let LaunchOptionsUpdate::Added(updated) = ensure_usercon_in_vdf(vdf).unwrap() else {
            panic!("expected Added");
        };
        assert!(updated.contains("\"-novid -vulkan +exec \\\"cfg/autoexec\\\" -usercon\""));
        assert_eq!(
            ensure_usercon_in_vdf(&updated).unwrap(),
            LaunchOptionsUpdate::AlreadyPresent
        );

        // Case-insensitive and should not match -userconfig
        let vdf_similar = vdf.replace("-novid", "-userconfig");
        let LaunchOptionsUpdate::Added(updated_sim) = ensure_usercon_in_vdf(&vdf_similar).unwrap()
        else {
            panic!("expected Added when only -userconfig is present");
        };
        assert!(updated_sim.contains("-userconfig"));
        assert!(updated_sim.contains(" -usercon\""));

        let vdf_upper = vdf.replace("-novid", "-USERCON");
        assert_eq!(
            ensure_usercon_in_vdf(&vdf_upper).unwrap(),
            LaunchOptionsUpdate::AlreadyPresent
        );
    }

    #[test]
    fn vdf_handles_empty_missing_launch_options_and_missing_440() {
        let vdf_empty = "\"UserLocalConfigStore\"\n{\n\t\"Software\"\n\t{\n\t\t\"Valve\"\n\t\t{\n\t\t\t\"Steam\"\n\t\t\t{\n\t\t\t\t\"apps\"\n\t\t\t\t{\n\t\t\t\t\t\"440\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"LaunchOptions\"\t\t\"\"\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t}\n}\n";
        let LaunchOptionsUpdate::Added(out_empty) = ensure_usercon_in_vdf(vdf_empty).unwrap() else {
            panic!("expected Added");
        };
        assert!(out_empty.contains("\"LaunchOptions\"\t\t\"-usercon\""));

        let vdf_no_lo = "\"UserLocalConfigStore\"\n{\n\t\"Software\"\n\t{\n\t\t\"Valve\"\n\t\t{\n\t\t\t\"Steam\"\n\t\t\t{\n\t\t\t\t\"apps\"\n\t\t\t\t{\n\t\t\t\t\t\"440\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"cloud\"\n\t\t\t\t\t\t{\n\t\t\t\t\t\t\t\"last_sync_state\"\t\t\"synchronized\"\n\t\t\t\t\t\t}\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t}\n}\n";
        let LaunchOptionsUpdate::Added(out_no_lo) = ensure_usercon_in_vdf(vdf_no_lo).unwrap() else {
            panic!("expected Added");
        };
        assert!(out_no_lo.contains("\t\t\t\t\t\t\"LaunchOptions\"\t\t\"-usercon\"\n\t\t\t\t\t}"));

        let vdf_no_440 = "\"UserLocalConfigStore\"\n{\n\t\"Software\"\n\t{\n\t\t\"Valve\"\n\t\t{\n\t\t\t\"Steam\"\n\t\t\t{\n\t\t\t\t\"apps\"\n\t\t\t\t{\n\t\t\t\t\t\"420\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"Playtime\"\t\t\"10\"\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t}\n}\n";
        let LaunchOptionsUpdate::Added(out_no_440) = ensure_usercon_in_vdf(vdf_no_440).unwrap() else {
            panic!("expected Added");
        };
        assert!(out_no_440.contains("\t\t\t\t\t\"440\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"LaunchOptions\"\t\t\"-usercon\"\n\t\t\t\t\t}\n\t\t\t\t}"));
    }

    #[test]
    fn vdf_ignores_decoy_440_blocks_and_multiline_braces_in_quotes() {
        let vdf = "\"UserLocalConfigStore\"\n\
{\n\
\t\"Notes\"\t\t\"multiline {\n}\nvalue\"\n\
\t\"depots\"\n\
\t{\n\
\t\t\"440\"\n\
\t\t{\n\
\t\t\t\"LaunchOptions\"\t\t\"decoy\"\n\
\t\t}\n\
\t}\n\
\t\"apps\"\n\
\t{\n\
\t\t\"440\"\n\
\t\t{\n\
\t\t\t\"UseSteamControllerConfig\"\t\t\"2\"\n\
\t\t}\n\
\t}\n\
\t\"Software\"\n\
\t{\n\
\t\t\"valve\"\n\
\t\t{\n\
\t\t\t\"steam\"\n\
\t\t\t{\n\
\t\t\t\t\"apps\"\n\
\t\t\t\t{\n\
\t\t\t\t\t\"440\"\n\
\t\t\t\t\t{\n\
\t\t\t\t\t\t\"cloud\"\n\
\t\t\t\t\t\t{\n\
\t\t\t\t\t\t\t\"LaunchOptions\"\t\t\"nested-decoy\"\n\
\t\t\t\t\t\t}\n\
\t\t\t\t\t\t\"Playtime\"\t\t\"100\"\n\
\t\t\t\t\t}\n\
\t\t\t\t}\n\
\t\t\t}\n\
\t\t}\n\
\t}\n\
\t\"controller_config\"\n\
\t{\n\
\t\t\"440\"\n\
\t\t{\n\
\t\t\t\"usetime\"\t\t\"10\"\n\
\t\t}\n\
\t}\n\
}\n";

        let LaunchOptionsUpdate::Added(updated) = ensure_usercon_in_vdf(vdf).unwrap() else {
            panic!("expected Added");
        };
        assert!(updated.contains("\"LaunchOptions\"\t\t\"decoy\""));
        assert!(updated.contains("\"LaunchOptions\"\t\t\"nested-decoy\""));
        assert!(updated.contains("\t\t\t\t\t\t\"Playtime\"\t\t\"100\"\n\t\t\t\t\t\t\"LaunchOptions\"\t\t\"-usercon\"\n\t\t\t\t\t}"));
        assert_eq!(
            ensure_usercon_in_vdf(&updated).unwrap(),
            LaunchOptionsUpdate::AlreadyPresent
        );
    }

    #[test]
    fn loginusers_picks_most_recent_or_highest_timestamp() {
        let with_most_recent = r#"
"users"
{
	"76561197960265828"
	{
		"MostRecent"		"0"
		"Timestamp"		"9999999"
	}
	"76561197960265928"
	{
		"MostRecent"		"1"
		"Timestamp"		"100"
	}
}
"#;
        assert_eq!(
            parse_most_recent_account_from_loginusers(with_most_recent),
            Some(200)
        );

        let modern_no_most_recent = r#"
"users"
{
	"76561197960265828"
	{
		"timestamp"		"1000"
	}
	"76561197960265928"
	{
		"timestamp"		"2000"
	}
}
"#;
        assert_eq!(
            parse_most_recent_account_from_loginusers(modern_no_most_recent),
            Some(200)
        );
    }
}
