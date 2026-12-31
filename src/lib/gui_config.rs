//! GUI-only storage and profile selection. CLI -p files remain independent.
use super::parameters::{Config, Parameter, Parameters, SESSION_ONLY_PARAMETERS};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const DEFAULT: &str = "params.json";
const BULK: &str = "bulk_overrides.json";
const LIVE: &str = "live_overrides.json";
const SHARED: &str = "settings.json";
const GENERAL: &str = "general_settings";
const WINDOW: [&str; 4] = [
    "global_sliding_window_enabled",
    "sliding_window_ticks",
    "sliding_window_detections",
    "per_algorithm",
];

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum Profile {
    #[default]
    Default,
    Bulk,
    Live,
}

impl Profile {
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Bulk => "Bulk scan",
            Self::Live => "Live scan",
        }
    }

    pub fn manual(live: bool) -> Self {
        if live {
            Self::Live
        } else {
            Self::Default
        }
    }
}

fn shared(section: &str, key: &str) -> bool {
    matches!(section, "rcon" | "tf2bd") || (section == GENERAL && !WINDOW.contains(&key))
}

fn partition(config: &Config, want_shared: bool) -> Config {
    let mut result = Config::new();
    for (name, section) in config {
        for (key, value) in section {
            if shared(name, key) == want_shared && !SESSION_ONLY_PARAMETERS.contains(&key.as_str())
            {
                result
                    .entry(name.clone())
                    .or_default()
                    .insert(key.clone(), value.clone());
            }
        }
    }
    result
}

fn merge(into: &mut Config, from: Config) {
    for (name, values) in from {
        into.entry(name).or_default().extend(values);
    }
}

#[derive(Default, Debug, Clone, PartialEq)]
pub struct Profiles {
    /// Convenient combined view in memory. Application settings are split off on disk.
    pub base: Config,
    bulk: Config,
    live: Config,
}

pub type Changes = HashSet<(String, String)>;

impl Profiles {
    pub fn layer(&self, profile: Profile) -> &Config {
        match profile {
            Profile::Default => &self.base,
            Profile::Bulk => &self.bulk,
            Profile::Live => &self.live,
        }
    }

    fn layer_mut(&mut self, profile: Profile) -> &mut Config {
        match profile {
            Profile::Default => &mut self.base,
            Profile::Bulk => &mut self.bulk,
            Profile::Live => &mut self.live,
        }
    }

    pub fn resolve(&self, profile: Profile) -> Config {
        let mut result = self.base.clone();
        if profile != Profile::Default {
            merge(&mut result, self.layer(profile).clone());
        }
        result
    }

    /// Keep a deliberate override when the parent later changes to the same value.
    /// Returning a control to its inherited value, or clicking its arrow, unsets it.
    pub fn apply_edits(&mut self, profile: Profile, edited: Config) {
        for (name, values) in edited {
            for (key, value) in values {
                if shared(&name, &key) {
                    continue;
                }
                let base = self.base.get(&name).and_then(|p| p.get(&key));
                let old = self
                    .layer(profile)
                    .get(&name)
                    .and_then(|p| p.get(&key))
                    .or(base);
                if old == Some(&value) {
                    continue;
                }
                if profile != Profile::Default && base == Some(&value) {
                    self.inherit(profile, &name, Some(&key));
                } else {
                    self.layer_mut(profile)
                        .entry(name.clone())
                        .or_default()
                        .insert(key, value);
                }
            }
        }
    }

    pub fn inherit(&mut self, profile: Profile, name: &str, key: Option<&str>) {
        if profile == Profile::Default {
            return;
        }
        let layer = self.layer_mut(profile);
        if let (Some(key), Some(section)) = (key, layer.get_mut(name)) {
            section.remove(key);
            if !section.is_empty() {
                return;
            }
        }
        layer.remove(name);
    }

    pub fn clear(&mut self, profile: Profile) {
        if profile != Profile::Default {
            self.layer_mut(profile).clear();
        }
    }

    pub fn count(&self, profile: Profile) -> usize {
        self.layer(profile).values().map(Parameters::len).sum()
    }

    pub fn changes(&self, saved: &Self, profile: Profile) -> Changes {
        let mut dirty = Changes::new();
        let (a, b) = (self.layer(profile), saved.layer(profile));
        // Look in both directions so removing an override is also an edit.
        for (current, other) in [(a, b), (b, a)] {
            for (name, values) in current {
                let previous = other.get(name);
                for (key, value) in values {
                    if !SESSION_ONLY_PARAMETERS.contains(&key.as_str())
                        && previous.and_then(|s| s.get(key)) != Some(value)
                    {
                        dirty.insert((name.clone(), key.clone()));
                    }
                }
            }
        }
        dirty
    }

    /// Fill missing keys from this build and migrate integer SteamIDs and typed numeric fields.
    /// Keep sections belonging to builds with other features, but never execute unknown algorithms.
    pub fn prepare(&mut self, defaults: &Config) {
        for (name, template) in defaults {
            let section = self.base.entry(name.clone()).or_default();
            for (key, default) in template {
                let current = section
                    .entry(key.clone())
                    .or_insert_with(|| default.clone());
                normalize(current, default);
                for layer in [&mut self.bulk, &mut self.live] {
                    if let Some(value) = layer.get_mut(name).and_then(|s| s.get_mut(key)) {
                        normalize(value, default);
                    }
                }
            }
        }
    }
}

fn normalize(value: &mut Parameter, default: &Parameter) {
    use Parameter::*;
    if std::mem::discriminant(value) == std::mem::discriminant(default) {
        return;
    }
    *value = match default {
        Float(_) => f32::try_from(&*value).ok().map(Float),
        Int(_) => i32::try_from(&*value).ok().map(Int),
        UInt(_) => u64::try_from(&*value).ok().map(UInt),
        String(_) => std::string::String::try_from(&*value).ok().map(String),
        Bool(_) => None,
    }
    .unwrap_or_else(|| default.clone());
}

pub fn enabled(config: &Config, defaults: &Config) -> HashMap<String, bool> {
    defaults
        .keys()
        .map(|name| {
            let on = matches!(
                config.get(name).and_then(|p| p.get("enabled")),
                Some(Parameter::Bool(true))
            );
            (name.clone(), on)
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Storage {
    pub root: PathBuf,
    exe_dir: PathBuf,
}

pub struct Loaded {
    pub profiles: Profiles,
    pub imported: bool,
    pub initialize: bool,
    pub notices: Vec<String>,
}

impl Storage {
    pub fn discover() -> Result<Self, String> {
        let mut exe_dir = std::env::current_exe().map_err(|e| e.to_string())?;
        exe_dir.pop();
        Self::at(exe_dir, Self::user_directory())
    }

    pub fn user_directory() -> Option<PathBuf> {
        #[cfg(windows)]
        let parent = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        #[cfg(not(windows))]
        let parent = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
        parent.filter(|p| p.is_absolute())
    }

    fn at(exe_dir: PathBuf, parent: Option<PathBuf>) -> Result<Self, String> {
        let portable = cfg!(feature = "experimental") && exe_dir.join("portable.flag").is_file();
        let root = if portable {
            exe_dir.clone()
        } else {
            parent
                .filter(|p| p.is_absolute())
                .ok_or("Cannot locate the user settings directory")?
                .join("tf2-demo-analyser")
        };
        fs::create_dir_all(&root).map_err(|e| format!("Cannot create {}: {e}", root.display()))?;
        Ok(Self { root, exe_dir })
    }

    pub fn recent(&self) -> PathBuf {
        self.root.join("recent_demos.txt")
    }
    pub fn reported(&self) -> PathBuf {
        self.root.join("cache").join("reported_ids.txt")
    }
    pub fn logs(&self) -> PathBuf {
        self.root.join("logs")
    }

    // Remember the original file's timestamp rather than keeping a second, active copy.
    // A user adding or changing params.json beside the executable gets a single explanation.
    fn notice_local_config(&self, local: &Path, first: bool, notices: &mut Vec<String>) {
        let Ok(meta) = local.metadata() else { return };
        let Ok(modified) = meta.modified() else {
            return;
        };
        let stamp = format!(
            "{}:{}",
            meta.len(),
            modified
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let marker = self.root.join("cache").join("local_params_stamp");
        if fs::read_to_string(&marker).ok().as_ref() != Some(&stamp) {
            if !first {
                notices.push(format!("Found a local params.json. The GUI uses the settings in {}. The local file was left untouched.", self.root.display()));
            }
            if let Err(e) = atomic_write(&marker, stamp.as_bytes()) {
                notices.push(e);
            }
        }
    }

    fn backup(&self, name: &str) -> PathBuf {
        self.root.join("backups").join(name)
    }

    /// A damaged file never becomes the next backup. Keep it for inspection before recovery.
    fn read(&self, name: &str, notices: &mut Vec<String>) -> Result<Config, String> {
        let path = self.root.join(name);
        match read_config(&path) {
            Ok(data) => Ok(data.unwrap_or_default()),
            Err(e) => {
                let backup = self.backup(name);
                let Some(data) = read_config(&backup)? else {
                    return Err(e);
                };
                let damaged = self.root.join("backups").join(format!(
                    "{name}.damaged-{}",
                    chrono::Utc::now().timestamp_millis()
                ));
                fs::copy(&path, &damaged)
                    .map_err(|err| format!("{e}\nCannot preserve the damaged file: {err}"))?;
                atomic_write(&path, &encode(&data)?)?;
                notices.push(format!(
                    "Restored {name} from backup. The unreadable copy is at {}.",
                    damaged.display()
                ));
                Ok(data)
            }
        }
    }

    pub fn load(&self) -> Result<Loaded, String> {
        let mut notices = Vec::new();
        let mut profiles = Profiles::default();
        let local = self.exe_dir.join(DEFAULT);
        let in_place = self.root == self.exe_dir;
        let new = !self
            .root
            .join(SHARED)
            .try_exists()
            .map_err(|e| e.to_string())?;
        let mut imported = false;
        let mut base = self.read(DEFAULT, &mut notices)?;
        // Only the first run can import an adjacent legacy file. Never search the working directory.
        if new && !in_place && !self.root.join(DEFAULT).exists() {
            match read_config(&local) {
                Ok(Some(legacy)) => {
                    base = legacy;
                    imported = true;
                }
                Ok(None) => {}
                Err(e) => notices.push(format!(
                    "{e} Using defaults. The original file is unchanged."
                )),
            }
        }
        if !in_place {
            self.notice_local_config(&local, new, &mut notices);
        }
        if new {
            for (name, dest) in [
                ("recent_demos.txt", self.recent()),
                ("reported_ids.txt", self.reported()),
            ] {
                let src = self.exe_dir.join(name);
                if src.is_file() && !dest.exists() {
                    if let Err(e) = fs::create_dir_all(dest.parent().unwrap())
                        .and_then(|_| fs::copy(&src, &dest))
                    {
                        notices.push(format!("Could not copy {name}: {e}"));
                    }
                }
            }
        }
        profiles.base = partition(&base, false);
        let settings = if new {
            base
        } else {
            self.read(SHARED, &mut notices)?
        };
        merge(&mut profiles.base, partition(&settings, true));
        profiles.bulk = partition(&self.read(BULK, &mut notices)?, false);
        profiles.live = partition(&self.read(LIVE, &mut notices)?, false);
        Ok(Loaded {
            profiles,
            imported,
            initialize: new,
            notices,
        })
    }

    // Validate all destinations before replacing any of the four files. If committing a
    // later file fails, roll back the files already written from this save's snapshots.
    fn save_files(&self, files: &[(&str, Config)]) -> Result<(), String> {
        let mut pending = Vec::new();
        for (name, data) in files {
            let path = self.root.join(name);
            let old = read_config(&path)?;
            if old.as_ref() == Some(data) {
                continue;
            }
            let previous = old.as_ref().map(encode).transpose()?;
            if let Some(bytes) = &previous {
                atomic_write(&self.backup(name), bytes)?;
            }
            pending.push((path, encode(data)?, previous));
        }
        for (i, (path, bytes, _)) in pending.iter().enumerate() {
            if let Err(mut error) = atomic_write(path, bytes) {
                for (written, _, old) in pending[..i].iter().rev() {
                    let result = match old {
                        Some(bytes) => atomic_write(written, bytes),
                        None => fs::remove_file(written).map_err(|e| e.to_string()),
                    };
                    if let Err(e) = result {
                        error.push_str(&format!(" Could not restore {}: {e}", written.display()));
                    }
                }
                return Err(error);
            }
        }
        Ok(())
    }

    pub fn save_shared(&self, base: &Config) -> Result<(), String> {
        self.save_files(&[(SHARED, partition(base, true))])
    }

    pub fn save(&self, profiles: &Profiles) -> Result<(), String> {
        self.save_files(&[
            (BULK, partition(&profiles.bulk, false)),
            (LIVE, partition(&profiles.live, false)),
            (DEFAULT, partition(&profiles.base, false)),
            (SHARED, partition(&profiles.base, true)),
        ])
    }
}

fn read_config(path: &Path) -> Result<Option<Config>, String> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("Cannot read {}: {e}", path.display())),
    };
    serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes))
        .map(Some)
        .map_err(|e| {
            format!(
                "Invalid settings in {} (line {}, column {}).",
                path.display(),
                e.line(),
                e.column()
            )
        })
}

fn encode(data: &Config) -> Result<Vec<u8>, String> {
    // Stable ordering makes hand editing and comparing backups practical.
    use std::collections::BTreeMap;
    let sorted: BTreeMap<_, _> = data
        .iter()
        .map(|(k, v)| (k, v.iter().collect::<BTreeMap<_, _>>()))
        .collect();
    serde_json::to_vec_pretty(&sorted).map_err(|e| e.to_string())
}

pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let write = || -> io::Result<()> {
        fs::create_dir_all(path.parent().unwrap())?;
        let mut file = fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    };
    write().map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot save {}: {e}", path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Parameter::{Bool, Int};
    use Profile::{Bulk, Live};
    const SAMPLE: &str = r#"{
        "general_settings":{"sliding_window_ticks":60,"ui_scale":130,"steam_api_key":"test-key"},
        "rcon":{"password":"private"},
        "tf2bd":{"active":false},
        "example":{"enabled":true,"min_hits":4,"target_player":"test","recorder_id":100},
        "optional":{"enabled":false}
    }"#;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "gui_profiles_{}_{}_{}",
                std::process::id(),
                chrono::Utc::now().timestamp_millis(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            fs::create_dir(dir.join("exe")).unwrap();
            Self(dir)
        }
        fn storage(&self) -> Storage {
            Storage::at(self.0.join("exe"), Some(self.0.join("user"))).unwrap()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn example() -> Profiles {
        Profiles {
            base: serde_json::from_str(SAMPLE).unwrap(),
            ..Profiles::default()
        }
    }

    #[test]
    fn first_launch_imports_once_and_preserves_original_files() {
        let fixture = Fixture::new();
        let storage = fixture.storage();
        let old = storage.exe_dir.join(DEFAULT);
        fs::write(&old, SAMPLE).unwrap();
        fs::write(storage.exe_dir.join("recent_demos.txt"), "old.dem").unwrap();
        fs::write(storage.exe_dir.join("reported_ids.txt"), "123").unwrap();
        fs::write(storage.exe_dir.join("params_bulk.json"), SAMPLE).unwrap();
        let first = storage.load().unwrap();
        assert!(first.imported && first.initialize);
        storage.save(&first.profiles).unwrap();
        assert_eq!(fs::read_to_string(&old).unwrap(), SAMPLE);
        assert_eq!(fs::read_to_string(storage.recent()).unwrap(), "old.dem");
        assert_eq!(fs::read_to_string(storage.reported()).unwrap(), "123");
        for file in [BULK, LIVE] {
            assert!(read_config(&storage.root.join(file))
                .unwrap()
                .unwrap()
                .is_empty());
        }
        let params = read_config(&storage.root.join(DEFAULT)).unwrap().unwrap();
        assert_eq!(params[GENERAL].len(), 1);
        assert_eq!(params["example"].len(), 2);
        assert!(!params.contains_key("rcon") && !params.contains_key("tf2bd"));
        let shared = read_config(&storage.root.join(SHARED)).unwrap().unwrap();
        assert!(shared["rcon"].contains_key("password") && shared["tf2bd"].contains_key("active"));
        assert!(!shared[GENERAL].contains_key("sliding_window_ticks"));
        assert!(!shared.contains_key("example"));
        fs::write(&old, "invalid").unwrap();
        let again = storage.load().unwrap();
        assert!(!again.imported && !again.initialize);
        assert_eq!(again.profiles, first.profiles);
        assert_eq!(again.notices.len(), 1);
        assert!(storage.load().unwrap().notices.is_empty());
    }

    #[test]
    fn invalid_legacy_file_is_preserved_and_explained() {
        let fixture = Fixture::new();
        let storage = fixture.storage();
        let local = storage.exe_dir.join(DEFAULT);
        fs::write(&local, "invalid").unwrap();
        let loaded = storage.load().unwrap();
        assert!(!loaded.imported);
        assert_eq!(loaded.notices.len(), 1);
        storage.save(&loaded.profiles).unwrap();
        assert_eq!(fs::read_to_string(local).unwrap(), "invalid");
    }

    #[test]
    fn failed_save_does_not_commit_unrelated_edits() {
        let fixture = Fixture::new();
        let storage = fixture.storage();
        let mut p = example();
        storage.save(&p).unwrap();
        p.bulk.insert(
            "example".into(),
            Parameters::from([("enabled".into(), Bool(false))]),
        );
        fs::write(storage.root.join(SHARED), "invalid").unwrap();
        assert!(storage.save(&p).is_err());
        assert!(read_config(&storage.root.join(BULK))
            .unwrap()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn sparse_edits_survive_switching_and_clearing_is_dirty() {
        let mut p = example();
        let snapshot = p.clone();
        let mut edit = p.resolve(Bulk);
        edit.get_mut("example")
            .unwrap()
            .insert("enabled".into(), Bool(false));
        edit.get_mut(GENERAL)
            .unwrap()
            .insert("ui_scale".into(), Int(120));
        p.apply_edits(Bulk, edit);
        let mut edit = p.resolve(Live);
        edit.get_mut("example")
            .unwrap()
            .insert("min_hits".into(), Int(12));
        p.apply_edits(Live, edit);
        assert_eq!(p.base, snapshot.base);
        assert_eq!(p.count(Bulk), 1);
        assert_eq!(p.count(Live), 1);
        assert_eq!(p.resolve(Bulk)["example"]["enabled"], Bool(false));
        assert_eq!(
            p.resolve(Profile::manual(false))["example"]["min_hits"],
            Int(4)
        );
        assert_eq!(
            p.resolve(Profile::manual(true))["example"]["min_hits"],
            Int(12)
        );
        let mut base = p.resolve(Profile::Default);
        base.get_mut("example")
            .unwrap()
            .insert("min_hits".into(), Int(12));
        p.apply_edits(Profile::Default, base);
        p.apply_edits(Live, p.resolve(Live));
        assert_eq!(p.count(Live), 1);
        p.base
            .get_mut("example")
            .unwrap()
            .insert("min_hits".into(), Int(5));
        assert_eq!(p.resolve(Bulk)["example"]["min_hits"], Int(5));
        assert_eq!(p.resolve(Live)["example"]["min_hits"], Int(12));
        let saved = p.clone();
        p.inherit(Live, "example", Some("min_hits"));
        assert_eq!(p.changes(&saved, Live).len(), 1);
        assert_eq!(p.resolve(Live)["example"]["min_hits"], Int(5));
        p.clear(Bulk);
        assert_eq!(p.resolve(Bulk), p.base);
    }

    #[test]
    fn round_trip_and_independent_shared_save() {
        let fixture = Fixture::new();
        let storage = fixture.storage();
        let mut p = example();
        let mut edit = p.resolve(Live);
        edit.get_mut(GENERAL)
            .unwrap()
            .insert("sliding_window_ticks".into(), Int(500));
        p.apply_edits(Live, edit);
        storage.save(&p).unwrap();
        let saved = storage.load().unwrap().profiles;
        p.base
            .get_mut("example")
            .unwrap()
            .insert("min_hits".into(), Int(100));
        let mut immediate = saved.base.clone();
        immediate
            .get_mut("rcon")
            .unwrap()
            .insert("port".into(), Int(123));
        storage.save_shared(&immediate).unwrap();
        let read = storage.load().unwrap().profiles;
        assert_eq!(read.base["rcon"]["port"], Int(123));
        assert_eq!(read.base["example"]["min_hits"], Int(4));
        assert_eq!(
            read.resolve(Live)[GENERAL]["sliding_window_ticks"],
            Int(500)
        );
        assert_eq!(read.count(Live), 1);
        assert!(read.base.contains_key("optional"));
        assert!(!read.base["example"].contains_key("target_player"));
        assert!(read.changes(&p, Live).is_empty());
    }

    #[test]
    fn invalid_file_recovers_last_good_copy_or_fails_without_overwriting() {
        let fixture = Fixture::new();
        let storage = fixture.storage();
        let path = storage.root.join(DEFAULT);
        let mut p = example();
        storage.save(&p).unwrap();
        p.base
            .get_mut("example")
            .unwrap()
            .insert("min_hits".into(), Int(7));
        storage.save(&p).unwrap();
        fs::write(&path, "bad").unwrap();
        assert!(storage.save(&p).is_err());
        let recovered = storage.load().unwrap();
        assert_eq!(recovered.notices.len(), 1);
        assert_eq!(recovered.profiles.base["example"]["min_hits"], Int(4));
        let shared = storage.root.join(SHARED);
        fs::write(&shared, "bad").unwrap();
        assert!(storage.load().is_err());
        assert_eq!(fs::read_to_string(&shared).unwrap(), "bad");
    }

    #[test]
    fn portable_flag_is_experimental_only() {
        let fixture = Fixture::new();
        fs::write(fixture.0.join("exe/portable.flag"), "").unwrap();
        let storage = fixture.storage();
        assert_eq!(
            storage.root == storage.exe_dir,
            cfg!(feature = "experimental")
        );
    }
}
